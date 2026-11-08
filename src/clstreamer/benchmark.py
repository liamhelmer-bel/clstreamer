"""Run initial comparison, then validation-selected pooling, int8 and cascade refinements."""
import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import INTENTS, prepare, write_splits
from .evaluation import bootstrap_accuracy, environment, runtime, scores
from .features import FeatureCache, TransformerFeatures
from .probes import LowRankProbe, ResidualOOD

DEPTHS = [6, 12, 18, 24, 30]


def fit_linear(x, y, xv, yv):
    candidates = []
    for c in [.1, 1, 10, 100]:
        model = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
        model.fit(x, y)
        prob = model.predict_proba(xv)
        candidates.append((f1_score(yv, prob.argmax(1), average="macro"), -c, model))
    best = max(candidates, key=lambda row: row[:2])
    return best[2], float(best[0])


def make_sparse(analyzer):
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=(3, 5) if analyzer == "char" else (1, 2),
                                 min_df=1, sublinear_tf=True, max_features=40000, dtype=np.float32)
    return vectorizer


def selection(candidates, tolerance=.01):
    """Choose shallowest candidate within one absolute macro-F1 point of the best validation score."""
    maximum = max(c["val_f1"] for c in candidates)
    return min((c for c in candidates if c["val_f1"] >= maximum - tolerance),
               key=lambda c: (c["depth"], -c["val_f1"], c["pooling"]))


def run_dataset(name, parts, args, results):
    output = Path(args.output)
    train, val, test = (parts[k] for k in ["train", "val", "test"])
    x, xv, xt = (frame.text.tolist() for frame in [train, val, test])
    y, yv, yt = (frame.label.to_numpy() for frame in [train, val, test])
    artifacts = output / "artifacts" / name
    artifacts.mkdir(parents=True, exist_ok=True)
    records = []
    predictions = {}

    def record(label, predictor, fit_s, metadata=None, sync=lambda: None):
        prob = predictor(xt)
        row = {"dataset": name, "method": label, "fit_wall_s": fit_s,
               **scores(yt, prob), "accuracy_ci95": bootstrap_accuracy(yt, prob),
               **runtime(predictor, xt, sync=sync, repeats=args.repeats), **(metadata or {})}
        predictions[label] = prob
        records.append(row)
        print(json.dumps({k: row[k] for k in ["dataset", "method", "accuracy", "macro_f1", "records_per_second", "cpu_ms_per_record"]}), flush=True)
        results["datasets"][name] = {"rows": records}
        (output / "results.json").write_text(json.dumps(results, indent=2))
        return row

    dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(y), 1)), y)
    record("majority", lambda texts: dummy.predict_proba(np.zeros((len(texts), 1))), 0.)
    sparse = {}
    for analyzer in ["word", "char"]:
        t0 = time.perf_counter()
        vectorizer = make_sparse(analyzer)
        features = vectorizer.fit_transform(x)
        head, val_f1 = fit_linear(features, y, vectorizer.transform(xv), yv)
        pipeline = Pipeline([("tfidf", vectorizer), ("head", head)])
        sparse[analyzer] = pipeline
        model_bytes = len(pickle.dumps(pipeline))
        record(f"tfidf_{analyzer}", pipeline.predict_proba, time.perf_counter() - t0,
               {"val_f1": val_f1, "C": head.C, "model_mib": model_bytes / 2**20})
        with (artifacts / f"tfidf_{analyzer}.pkl").open("wb") as f:
            pickle.dump(pipeline, f)

    all_texts = x + xv + xt
    ood_offset = len(all_texts)
    if "ood_val" in parts:
        all_texts += parts["ood_val"].text.tolist() + parts["ood_test"].text.tolist()
    cache = FeatureCache(output / "cache")
    offsets = [len(x), len(x) + len(xv), len(x) + len(xv) + len(xt)]

    def partition(values):
        return values[:offsets[0]], values[offsets[0]:offsets[1]], values[offsets[1]:offsets[2]]

    t0 = time.perf_counter()
    encoder = TransformerFeatures("models/minilm-l6", "encoder", args.device, args.threads, args.max_length)
    encoder_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    mini = cache.extract(encoder, f"{name}_mini", all_texts, [0], ["mean"])[0, "mean"]
    harvest_s = time.perf_counter() - t0
    h, hv, _ = partition(mini)
    t0 = time.perf_counter()
    head, val_f1 = fit_linear(h, y, hv, yv)
    fit_s = time.perf_counter() - t0
    record("minilm_linear", lambda texts: head.predict_proba(encoder.single(texts, 0, "mean")), fit_s,
           {"val_f1": val_f1, "C": head.C, "model_mib": encoder.parameter_bytes() / 2**20,
            "load_wall_s": encoder_load, "harvest_wall_s_or_cache": harvest_s}, encoder.sync)
    del encoder
    gc.collect()

    t0 = time.perf_counter()
    decoder = TransformerFeatures("models/smollm2-135m", "decoder", args.device, args.threads, args.max_length)
    decoder_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    harvested = cache.extract(decoder, f"{name}_decoder", all_texts, DEPTHS, ["last", "mean"])
    harvest_s = time.perf_counter() - t0
    candidates = []
    t0 = time.perf_counter()
    for depth in DEPTHS:
        for pooling in ["last", "mean"]:
            h, hv, _ = partition(harvested[depth, pooling])
            model, val_f1 = fit_linear(h, y, hv, yv)
            candidates.append({"depth": depth, "pooling": pooling, "val_f1": val_f1, "head": model})
    search_s = time.perf_counter() - t0
    initial = selection([c for c in candidates if c["pooling"] == "last"])
    full = next(c for c in candidates if c["depth"] == 30 and c["pooling"] == "last")
    refined = selection(candidates)
    sweeps = [{k: v for k, v in c.items() if k != "head"} | {"C": c["head"].C} for c in candidates]
    for label, chosen in [("decoder_full_last", full), ("decoder_truncated_last", initial)]:
        depth, pooling, head = chosen["depth"], chosen["pooling"], chosen["head"]
        decoder.truncate(depth)
        record(label, lambda texts: head.predict_proba(decoder.single(texts, depth, pooling)), search_s,
               {"depth": depth, "pooling": pooling, "val_f1": chosen["val_f1"], "C": head.C,
                "model_mib": decoder.parameter_bytes() / 2**20, "load_wall_s": decoder_load,
                "harvest_wall_s_or_cache": harvest_s}, decoder.sync)

    depth, pooling, head = initial["depth"], "last", initial["head"]
    h, hv, ht = partition(harvested[depth, pooling])
    t0 = time.perf_counter()
    lowrank = LowRankProbe(seed=args.seed).fit(h, y)
    fit_s = time.perf_counter() - t0
    decoder.truncate(depth)
    record("decoder_lowrank4", lambda texts: lowrank.predict_proba(decoder.single(texts, depth, pooling)), fit_s,
           {"depth": depth, "pooling": pooling, "val_f1": f1_score(yv, lowrank.predict_proba(hv).argmax(1), average="macro")}, decoder.sync)

    # Save the first run before applying refinements. Same test is reused: refinements are exploratory.
    first = [row for row in records]
    (output / f"{name}_first_run.json").write_text(json.dumps(first, indent=2))
    print(f"FIRST RUN COMPLETE {name}: validation-selected refinement {refined['depth']}/{refined['pooling']}", flush=True)
    depth, pooling, head = refined["depth"], refined["pooling"], refined["head"]
    decoder.truncate(depth)
    record("decoder_pooling_refined", lambda texts: head.predict_proba(decoder.single(texts, depth, pooling)), search_s,
           {"depth": depth, "pooling": pooling, "val_f1": refined["val_f1"], "C": head.C,
            "model_mib": decoder.parameter_bytes() / 2**20}, decoder.sync)
    h, hv, ht = partition(harvested[depth, pooling])
    lexical = max(sparse.values(), key=lambda m: f1_score(yv, m.predict(xv), average="macro"))
    lexical_val = lexical.predict_proba(xv)
    neural_val = head.predict_proba(hv)
    fusion = max([(f1_score(yv, (alpha * neural_val + (1 - alpha) * lexical_val).argmax(1), average="macro"), alpha)
                  for alpha in [.25, .5, .75]], key=lambda v: (v[0], -v[1]))
    alpha = fusion[1]

    def hybrid(texts):
        return alpha * head.predict_proba(decoder.single(texts, depth, pooling)) + (1 - alpha) * lexical.predict_proba(texts)

    record("hybrid_lexical_decoder", hybrid, search_s,
           {"depth": depth, "pooling": pooling, "alpha_neural": alpha, "val_f1": fusion[0]}, decoder.sync)
    cascade_rows = []
    for budget in [.1, .25, .5]:
        threshold = float(np.quantile(lexical_val.max(1), budget))

        def cascade(texts):
            prob = lexical.predict_proba(texts)
            routed = prob.max(1) < threshold
            if routed.any():
                subset = [text for text, selected in zip(texts, routed) if selected]
                prob[routed] = head.predict_proba(decoder.single(subset, depth, pooling))
            return prob

        row = record(f"cascade_{int(budget * 100)}pct", cascade, search_s,
                     {"depth": depth, "pooling": pooling, "confidence_threshold": threshold,
                      "test_routed_fraction": float(np.mean(lexical.predict_proba(xt).max(1) < threshold))}, decoder.sync)
        cascade_rows.append(row)

    # OOD basis is fitted only to training activations; calibrate threshold on ID validation.
    ood_rows = []
    if "ood_test" in parts:
        features = harvested[depth, pooling]
        ov = features[ood_offset:ood_offset + len(parts["ood_val"])]
        ot = features[ood_offset + len(parts["ood_val"]):]
        id_test_p = head.predict_proba(ht)
        ood_test_p = head.predict_proba(ot)
        for rank in [4, .95]:
            detector = ResidualOOD(rank).fit(h)
            threshold = float(np.quantile(detector.score(hv), .95))
            ids, oods = detector.score(ht), detector.score(ot)
            ood_rows.append({"method": f"pca_residual_{rank}", "actual_rank": int(detector.pca.n_components_),
                             "ood_auroc": float(roc_auc_score([0] * len(ids) + [1] * len(oods), np.r_[ids, oods])),
                             "id_acceptance": float(np.mean(ids <= threshold)),
                             "ood_recall": float(np.mean(oods > threshold))})
        id_score, ood_score = 1 - id_test_p.max(1), 1 - ood_test_p.max(1)
        threshold = float(np.quantile(1 - head.predict_proba(hv).max(1), .95))
        accepted = id_score <= threshold
        ood_rows.append({"method": "one_minus_max_probability", "ood_auroc": float(roc_auc_score(
            [0] * len(id_score) + [1] * len(ood_score), np.r_[id_score, ood_score])),
            "id_acceptance": float(accepted.mean()), "ood_recall": float(np.mean(ood_score > threshold)),
            "accepted_id_accuracy": float(accuracy_score(yt[accepted], id_test_p[accepted].argmax(1)))})

    # Save a deployable frozen-head artifact, and optional int8 inference variant.
    with (artifacts / "decoder_head.pkl").open("wb") as f:
        pickle.dump({"head": head, "depth": depth, "pooling": pooling, "max_length": args.max_length,
                     "model": "HuggingFaceTB/SmolLM2-135M",
                     "labels": INTENTS if name == 'clinc' else ['normal', 'anomalous']}, f)
    if args.device == "cpu":
        t0 = time.perf_counter()
        decoder.quantize()
        quant_s = time.perf_counter() - t0
        record("decoder_int8", lambda texts: head.predict_proba(decoder.single(texts, depth, pooling)), quant_s,
               {"depth": depth, "pooling": pooling, "model_mib": decoder.parameter_bytes() / 2**20}, decoder.sync)
    results["datasets"][name] = {"rows": records, "layer_sweep": sweeps, "ood": ood_rows}
    np.savez_compressed(output / f"{name}_predictions.npz", y=yt,
                        **{key: value for key, value in predictions.items()})
    (output / "results.json").write_text(json.dumps(results, indent=2))
    del decoder
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="results/run1")
    parser.add_argument("--datasets", nargs="+", default=["bgl", "csic", "clinc"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    datasets = prepare(args.data, args.seed)
    write_splits(datasets, output / "splits")
    results = {"config": vars(args), "environment": environment(args.threads, args.device), "datasets": {}}
    with threadpool_limits(limits=args.threads):
        for name in args.datasets:
            run_dataset(name, datasets[name], args, results)
    (output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
