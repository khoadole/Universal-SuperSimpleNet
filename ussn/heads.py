"""Frozen backbone shared by many independent SuperSimpleNet heads.

Every head is one adaptor + discriminator with its own optimiser. Heads see exactly the
same augmented batches, so comparisons between heads of one run are paired by design.
"""
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.loss import focal_loss
from model.feature_extractor import FeatureExtractor
from model.supersimplenet import Discriminator, FeatureAdaptor

RMS_SCALE = 5.4527  # mean per-image feature RMS on the Variety training categories


@dataclass
class HeadSpec:
    name: str
    score_mode: str = "abs"        # abs | contrast | hybrid
    img_balance: bool = False
    norm_var_w: float = 0.0
    map_flat_w: float = 0.0
    margin: float = 0.5
    fold: int = -1                 # >=0: never trains on source categories of this fold
    grid: int = 64                 # head grid: 64 (x2 upsampled tokens, as SSN) or 32
    adapt_dim: int = 384
    extra: dict = field(default_factory=dict)


class Backbone(nn.Module):
    def __init__(self, name="timm:vit_small_patch16_dinov3.lvd1689m", layers=(6, 10), size=512,
                 rms_scale=RMS_SCALE, feature_norm="rms"):
        super().__init__()
        self.fx = FeatureExtractor(backbone=name, layers=list(layers), patch_size=3,
                                   image_size=(size, size), feature_norm=feature_norm,
                                   feature_norm_scale=rms_scale)
        self.fx._logged_stats = True
        self.fx.eval().requires_grad_(False)
        self.dim = self.fx.feature_dim[0]

    @torch.no_grad()
    def forward(self, x, grids=(64,)):
        """{grid: (B, C, grid, grid)} float32 features."""
        out = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            raw = self.fx._as_list(self.fx.feature_extractor(x))
        for g in grids:
            f = torch.cat([F.interpolate(r.float(), size=(g, g), mode="bilinear", align_corners=True)
                           if r.shape[-1] != g else r.float() for r in raw], 1)
            f = self.fx.pooler(f)
            if self.fx.feature_norm == "rms":
                rms = f.pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-6).sqrt()
                f = f * (self.fx.feature_norm_scale / rms)
            out[g] = f
        return out


class Head(nn.Module):
    def __init__(self, spec: HeadSpec, in_dim):
        super().__init__()
        self.spec = spec
        self.adaptor = FeatureAdaptor(projection_dim=in_dim, out_dim=spec.adapt_dim)
        self.disc = Discriminator(projection_dim=spec.adapt_dim, hidden_dim=1024,
                                  feature_w=spec.grid, feature_h=spec.grid,
                                  config={"score_mode": spec.score_mode, "stop_grad": True})

    def forward(self, feats):
        a = self.adaptor(feats)
        return self.disc(seg_features=a, cls_features=a)

    def param_groups(self, lr_scale=1.0):
        seg, dec = self.disc.get_params()
        return [{"params": list(self.adaptor.parameters()), "lr": 1e-4 * lr_scale},
                {"params": list(seg), "lr": 2e-4 * lr_scale, "weight_decay": 1e-5},
                {"params": list(dec), "lr": 2e-4 * lr_scale, "weight_decay": 1e-5}]


def head_loss(amap, score, mask, label, spec: HeadSpec):
    """Same objective as train_residual(): focal + truncated L1 on the map, focal on the
    score, and the three optional calibration terms."""
    amap, score, th = amap.float(), score.float(), spec.margin
    focal = focal_loss(torch.sigmoid(amap), mask, reduction=None).mean()
    good, bad = amap[mask == 0], amap[mask > 0]
    seg = focal + (torch.clip(good + th, min=0).mean() if good.numel() else 0) \
        + (torch.clip(-bad + th, min=0).mean() if bad.numel() else 0)
    p = torch.sigmoid(score)
    if spec.img_balance:
        fl = focal_loss(p, label, reduction=None)
        pos = label > 0.5
        w = torch.where(pos, 1.0 / pos.sum().clamp(min=1), 1.0 / (~pos).sum().clamp(min=1))
        img = (fl * w).sum() / 2
    else:
        img = focal_loss(p, label)
    loss = seg + img
    if spec.norm_var_w > 0:
        s = p[label <= 0.5]
        if s.numel() >= 2:
            loss = loss + spec.norm_var_w * s.var()
    if spec.map_flat_w > 0:
        g = label <= 0.5
        if g.any():
            loss = loss + spec.map_flat_w * torch.sigmoid(amap[g]).flatten(1).var(dim=1).mean()
    return loss


def save_heads(heads, path, meta):
    torch.save({"specs": [asdict(h.spec) for h in heads],
                "states": [h.state_dict() for h in heads], "meta": meta}, path)


def load_heads(path, in_dim, device="cuda", names=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    heads = []
    for sp, st in zip(ck["specs"], ck["states"]):
        if names and sp["name"] not in names:
            continue
        h = Head(HeadSpec(**sp), in_dim)
        h.load_state_dict(st)
        heads.append(h.to(device).eval())
    return heads, ck["meta"]
