"""
Residual features against a bank of normal reference images.

Idea and residual formulation from ResAD (NeurIPS 2024) and its follow-up
ADPretrain (NeurIPS 2025), both by Xincheng Yao et al.:
    https://github.com/xcyao00/ResAD
    https://github.com/xcyao00/ADPretrain
The nearest-neighbour patch matching against a memory bank of normal features
follows PatchCore (Roth et al., CVPR 2022) and AnomalyDINO (Damm et al., WACV 2025):
    https://github.com/amazon-science/patchcore-inspection
    https://github.com/dammsi/AnomalyDINO

Why this exists: SuperSimpleNet's discriminator sees the absolute feature f(x)
and must answer "is this normal?", which forces it to memorise one specific
product. Feeding it the residual f(x) - f(nearest normal reference) instead
changes the question to "is this deviation anomalous?", which is product-agnostic
and therefore transfers to products never seen during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ReferenceBank(nn.Module):
    """
    Holds patch features of K normal reference images and turns an input feature
    map into a residual map.

    Args:
        chunk: rows of the query matched per matmul. A K=8 bank at a 64x64 grid
            holds 32k vectors; matching 32k queries against it in one go would
            allocate a 32k x 32k similarity matrix (~4 GB in fp32), so the query
            is processed in chunks.
    """

    def __init__(self, chunk: int = 4096) -> None:
        super().__init__()
        self.chunk = chunk
        self.bank_raw: Tensor | None = None
        self.bank_norm: Tensor | None = None

    # cap on the similarity matrix in elements (~640 MB fp32). A finer feature grid
    # grows both the query and the bank, so a fixed chunk that fits at 64x64 is 39x
    # too large at 160x160; the chunk is shrunk to keep the matrix within budget.
    SIM_BUDGET = 160_000_000

    @torch.no_grad()
    def build(self, ref_features: Tensor) -> None:
        """Build the bank from reference features of shape (K, C, H, W)."""
        channels = ref_features.shape[1]
        flat = ref_features.permute(0, 2, 3, 1).reshape(-1, channels)
        self.bank_raw = flat
        # matching is done on direction only; magnitude is kept for the subtraction
        self.bank_norm = F.normalize(flat, dim=1)
        self.chunk = max(256, min(self.chunk, self.SIM_BUDGET // max(len(flat), 1)))

    def forward(self, features: Tensor) -> Tensor:
        """(B, C, H, W) -> residual (B, C, H, W)."""
        if self.bank_raw is None:
            raise RuntimeError("ReferenceBank.build() must be called before forward()")

        b, c, h, w = features.shape
        query = features.permute(0, 2, 3, 1).reshape(-1, c)
        query_norm = F.normalize(query, dim=1)

        indices = []
        for start in range(0, query_norm.shape[0], self.chunk):
            sim = query_norm[start : start + self.chunk] @ self.bank_norm.T
            indices.append(sim.argmax(dim=1))
        matched = self.bank_raw[torch.cat(indices)]

        residual = query - matched
        return residual.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def distance(self, features: Tensor) -> Tensor:
        """
        (B, C, H, W) -> (B, 1, H, W) nearest-neighbour cosine distance.

        Training-free anomaly map, used as the no-learning floor that the
        learned residual head has to beat.
        """
        b, c, h, w = features.shape
        query_norm = F.normalize(features.permute(0, 2, 3, 1).reshape(-1, c), dim=1)

        best = []
        for start in range(0, query_norm.shape[0], self.chunk):
            sim = query_norm[start : start + self.chunk] @ self.bank_norm.T
            best.append(1.0 - sim.max(dim=1).values)
        return torch.cat(best).reshape(b, 1, h, w)
