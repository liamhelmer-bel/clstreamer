The clm-weight-space-tagger skill is now saved and active. It captures the complete workflow for bootstrapping ground-truth samples, harvesting residual stream activations to truncate a small CLM at its optimal semantic layer, initializing low-rank weight patches with local gradient refinement, and routing drifted records via subspace uncertainty detection.

Try testing the skill with a prompt like:

"Use clm-weight-space-tagger to build a PyTorch stream processor on top of Qwen-0.5B that detects obfuscated SQL injection and retry storms in raw nginx logs."

"Help me set up an activation-harvesting weight probe to tag 5 million unstructured support tickets across 12 issue categories."

clm-weight-space-tagger
Interactively customize a small Causal Language Model (CLM) using Weight-Space Programming (WSP), activation harvesting, and local gradient steps for high-throughput dataset tagging, log stream processing, and deep retrieval. Use when the user asks to tag large unstructured datasets, build a semantic log stream processor, compile neural probes, or apply weight-space edits and activation steering to a worker model.

Instructions
clm-weight-space-tagger
Customize a frozen, layer-truncated Causal Language Model (CLM) by harvesting residual stream activations, initializing low-rank subspace weight patches, and running local gradient steps to classify, tag, or filter massive unstructured datasets and real-time streams without token generation.

When to Use
Tagging or filtering large unstructured datasets where full LLM token generation per record is too slow or costly
Building a real-time semantic stream processor for logs, events, or telemetry with sub-millisecond batch latency
Compiling custom mid-layer neural probes or weight-space patches from small labeled or RLM-annotated samples
Handling concept drift in data streams by detecting high-uncertainty activations and hot-swapping orthogonal weight updates
Steps
1. Define the Tagging Spec and Bootstrap Ground Truth
Establish the target classification or tagging objective and construct a contrastive bootstrap set (typically 100 to 500 examples) from the raw dataset or stream.

Sample a representative slice of raw unstructured records (including messy edge cases and normal baseline records).
Label the sample using high-reasoning LLM calls or interactive user feedback to separate positive target examples ($D^+$) from negative baseline examples ($D^-$).
Verify class balance: ensure at least 30 examples per class before harvesting activations to prevent rank collapse.
2. Harvest Contrastive Activations and Select the Truncation Layer
Run a single forward prefill pass (no autoregressive decoding) through a small open-weight CLM (such as 135M to 1B parameters) and record hidden states across layers to find where the target concept separates cleanly.

Register forward hooks on the residual stream output of each transformer block $l \in {1, \dots, L_{\text{max}}}$.
Extract the last-token (or mean-pooled) hidden state $h_i^{(l)} \in \mathbb{R}^d$ for each sample $i$ in $D^+$ and $D^-$.
Compute the contrastive mean difference vector for each layer: $$\mu^{(l)} = \frac{1}{|D^+|} \sum_{i \in D^+} h_i^{(l)} - \frac{1}{|D^-|} \sum_{j \in D^-} h_j^{(l)}$$
Select the optimal truncation layer $L^*$ (typically between 40% and 70% of total depth) that maximizes linear separability (measured via Fisher discriminant ratio or held-out AUROC) while minimizing forward-pass compute.
Truncate the worker CLM by discarding layers above $L^$ and freezing all base parameters in layers $1$ to $L^$.
3. Program the Weight Patch and Run Local Gradient Refinement
Initialize the probe or low-rank weight patch directly in weight space using the harvested subspace, then refine with local gradient steps on the cached activations.

import torch
import torch.nn as nn
import torch.nn.functional as F

class SubspaceWeightProbe(nn.Module):
    def __init__(self, d_model: int, rank: int = 4, num_tags: int = 1):
        super().__init__()
        self.U = nn.Parameter(torch.randn(d_model, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(rank, num_tags) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_tags))
        self.register_buffer("in_manifold_proj", torch.eye(d_model, rank))

    def init_from_contrastive_activations(self, H_pos: torch.Tensor, H_neg: torch.Tensor):
        # Weight-Space Programming initialization via SVD on contrastive covariance
        delta = H_pos.mean(dim=0, keepdim=True) - H_neg.mean(dim=0, keepdim=True)
        centered = torch.cat([H_pos - H_pos.mean(0), H_neg - H_neg.mean(0)], dim=0)
        _, _, Vt = torch.linalg.svd(centered, full_matrices=False)
        with torch.no_grad():
            self.U.copy_(Vt[:self.U.shape[1]].T)
            self.U[:, 0] = F.normalize(delta.squeeze(0), dim=0)
            self.in_manifold_proj.copy_(F.normalize(self.U.detach(), dim=0))

    def forward(self, h: torch.Tensor):
        h_norm = F.normalize(h, dim=-1)
        logits = (h_norm @ self.U) @ self.V + self.bias
        # Epistemic uncertainty: residual energy outside harvested subspace
        proj = (h_norm @ self.in_manifold_proj) @ self.in_manifold_proj.T
        ood_score = torch.norm(h_norm - proj, dim=-1)
        return logits, ood_score
Initialize the first column of the projection matrix directly with the normalized contrastive vector $\hat{\mu}^{(L^*)}$ and remaining columns with the top principal components of the harvested activations.
Train only the lightweight probe parameters (U, V, bias) on the cached activations $H^{(L^*)}$ for 30 to 100 steps using AdamW with weight decay and binary cross-entropy with logits loss.
Validate on a 20% held-out split of harvested activations. Confirm that held-out F1 or AUROC exceeds the target threshold (default >= 0.90) before deploying to the fast path.
4. Execute High-Throughput Sweep with Uncertainty Routing
Deploy the truncated CLM and compiled weight probe as a batched tensor filter over the full dataset or live stream.

Batch incoming logs or documents and run a single torch.no_grad() forward pass through layers $1 \dots L^*$.
Compute tag probabilities $p = \sigma(\text{logits})$ and epistemic uncertainty scores (ood_score plus predictive entropy $H(p) = -p \log p - (1-p) \log(1-p)$).
Route records using a two-tier threshold:
Fast Path (Low Uncertainty): Emit tags directly at tensor speeds.
Slow Path (High Entropy or High OOD Score): Buffer uncertain records and send a deduplicated batch back to the Root LLM or human operator for inspection.
5. Orthogonal Hot-Swapping for Concept Drift and Multi-Tagging
When updating weights to handle drifted log formats or false positives without breaking existing tag boundaries, project new weight updates into the null space of previously preserved activations.

Collect the activation matrix $H_{\text{preserve}}$ of records whose behavior must not change.
Compute the SVD of the covariance matrix $C = H_{\text{preserve}}^T H_{\text{preserve}} = U \Sigma U^T$.
Construct the null-space projection matrix $P_{\text{null}} = I - U_{\text{top}} U_{\text{top}}^T$, where $U_{\text{top}}$ spans the dominant eigenvectors of $C$.
Project any new weight delta $\Delta W$ via $\Delta W_{\text{ortho}} = P_{\text{null}} \Delta W$ before applying it to the layer or probe, ensuring zero first-order interference with existing tags.
Gotchas
Layer Selection Too Early or Too Late: Probing at layer 1 or 2 only captures surface token identity (acting like a glorified regex), whereas probing at the final layer of a CLM captures next-token formatting bias rather than semantic state. Always sweep middle layers first.
Activation Norm Explosion: Raw residual stream norms grow across transformer layers. Always L2-normalize or LayerNorm harvested hidden states $h^{(l)}$ before computing contrastive directions or OOD scores.
Overfitting Small Bootstrap Sets: Running hundreds of gradient steps on fewer than 50 examples memorizes noise. Restrict rank ($r \le 8$), initialize with the contrastive mean vector, and apply early stopping on a validation split.
Uncalibrated Thresholds on Imbalanced Streams: In log streams where anomalies are rare (e.g., 0.01%), a default 0.5 probability cutoff causes high false positives. Calibrate the decision threshold on a negative baseline window to match your target false-positive budget.
