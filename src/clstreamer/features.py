"""Identical raw block-output pooling during harvesting and truncated inference."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer


class TransformerFeatures:
    def __init__(self, path, kind, device="cpu", threads=4, max_length=128):
        torch.set_num_threads(threads)
        self.path, self.kind, self.device = str(path), kind, device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                               torch_dtype=torch.float32,
                                               attn_implementation="sdpa").to(device).eval()
        self.all_layers = list(self.model.layers) if kind == "decoder" else []
        self.depth = len(self.all_layers)
        self.quantized = False

    def truncate(self, depth):
        if self.kind != "decoder":
            raise ValueError("Only decoder models can be truncated here")
        self.model.layers = torch.nn.ModuleList(self.all_layers[:depth])
        self.model.config.num_hidden_layers = depth
        self.depth = depth

    def quantize(self):
        if self.device != "cpu":
            raise ValueError("Dynamic int8 variant is CPU-only")
        if self.quantized:
            raise ValueError("Already quantized")
        self.model = torch.ao.quantization.quantize_dynamic(
            self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False)
        self.quantized = True

    def sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    @torch.inference_mode()
    def encode(self, texts, depths=None, poolings=("last",), batch_size=32):
        depths = list(depths or [self.depth])
        output = {(d, p): [] for d in depths for p in poolings}
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(list(texts[start:start + batch_size]), padding=True,
                                   truncation=True, max_length=self.max_length, return_tensors="pt")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            mask = batch["attention_mask"]
            last = mask.sum(1) - 1

            def capture(depth):
                def hook(_module, _inputs, result):
                    h = result[0] if isinstance(result, tuple) else result
                    for pooling in poolings:
                        if pooling == "last":
                            pooled = h[torch.arange(len(h), device=h.device), last]
                        elif pooling == "mean":
                            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                        else:
                            raise ValueError(pooling)
                        output[depth, pooling].append(pooled.float().cpu().numpy())
                return hook

            handles = []
            try:
                if self.kind == "decoder":
                    handles = [self.model.layers[d - 1].register_forward_hook(capture(d)) for d in depths]
                    self.model(**batch, use_cache=False)
                else:
                    h = self.model(**batch).last_hidden_state
                    capture(0)(None, None, h)
            finally:
                for handle in handles:
                    handle.remove()
        return {key: normalize(np.concatenate(value)).astype(np.float32) for key, value in output.items()}

    def single(self, texts, depth=None, pooling="last", batch_size=32):
        d = self.depth if depth is None else depth
        return self.encode(texts, [d], [pooling], batch_size)[d, pooling]

    def parameter_bytes(self):
        # Dynamic quantized modules store packed weights outside parameters().
        import io
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        return buffer.tell()


class FeatureCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def extract(self, encoder, name, texts, depths, poolings):
        # Include precision, runtime, requested tensors, and weight content. A
        # changed model or quantization must never silently reuse old features.
        weights = hashlib.sha256()
        model_files = [p for p in Path(encoder.path).iterdir()
                       if p.suffix in {'.safetensors', '.json', '.txt'}]
        for path in sorted(model_files):
            with path.open('rb') as source:
                for chunk in iter(lambda: source.read(2**20), b''):
                    weights.update(chunk)
        signature = {'texts': list(texts), 'model': weights.hexdigest(),
                     'config': encoder.model.config.to_dict(), 'max_length': encoder.max_length,
                     'truncation_side': encoder.tokenizer.truncation_side,
                     'padding_side': encoder.tokenizer.padding_side,
                     'depths': list(depths), 'poolings': list(poolings), 'device': encoder.device,
                     'torch': torch.__version__, 'quantized': encoder.quantized,
                     'dtype': str(next(encoder.model.parameters()).dtype)}
        checksum = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        path = self.directory / f"{name}_{checksum}.npz"
        if path.exists():
            with np.load(path) as saved:
                return {(d, p): saved[f"d{d}_{p}"] for d in depths for p in poolings}
        values = encoder.encode(texts, depths, poolings)
        np.savez_compressed(path, **{f"d{d}_{p}": value for (d, p), value in values.items()})
        return values
