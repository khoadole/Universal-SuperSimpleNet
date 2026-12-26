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
from model.supersimplenet import Discriminator, FeatureAdaptor, init_weights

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
    input: str = "raw"             # '+'-joined blocks of: raw center inorm selfref proto
    mixstyle: float = 0.0          # probability of mixing feature statistics between images
    shuffle: bool = False          # grid 32 only: predict a 64x64 map as 2x2 sub-cells per token
    extra: dict = field(default_factory=dict)

    @property
    def map_grid(self):
        return self.grid * (2 if self.shuffle else 1)


BACKBONES = {   # name: (timm model, blocks, input size, mean feature RMS on source images)
    "dinov3_s": ("timm:vit_small_patch16_dinov3.lvd1689m", (6, 10), 512, RMS_SCALE),
    "dinov3_b": ("timm:vit_base_patch16_dinov3.lvd1689m", (6, 10), 512, None),
    "dinov2_s": ("timm:vit_small_patch14_reg4_dinov2.lvd142m", (6, 10), 448, None),
    "wrn50": ("wide_resnet50_2", ("layer2", "layer3"), 512, None),
}


class Backbone(nn.Module):
    """rms_scale=None: features are brought to RMS_SCALE, so every backbone feeds the heads
    at the same scale and the head learning rates stay comparable."""

    def __init__(self, key="dinov3_s", feature_norm="rms"):
        super().__init__()
        name, layers, self.size, rms = BACKBONES[key]
        self.key = key
        self.fx = FeatureExtractor(backbone=name, layers=list(layers), patch_size=3,
                                   image_size=(self.size, self.size), feature_norm=feature_norm,
                                   feature_norm_scale=rms or RMS_SCALE,
                                   timm_kwargs={"dynamic_img_size": True} if "dinov2" in name else None)
        self.fx._logged_stats = True
        self.fx.eval().requires_grad_(False)
        self.dim = self.fx.feature_dim[0]

    @torch.no_grad()
    def forward(self, x, grids=(64,)):
        """{grid: (B, C, grid, grid)} float32 features."""
        out = {}
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True)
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


@torch.no_grad()
def self_reference(f, k=16, radius=2, grid=32):
    """Mean of the k most similar patches elsewhere in the same image, for every patch.

    Similarity is the cosine on a `grid` x `grid` token map; patches closer than `radius`
    cells are excluded, because neighbours always match. No other image is involved."""
    b, c, g, _ = f.shape
    x = F.interpolate(f, size=(grid, grid), mode="bilinear", align_corners=True) if g != grid else f
    v = x.flatten(2).transpose(1, 2)                                  # B, N, C
    n = F.normalize(v - v.mean(1, keepdim=True), dim=-1).half()       # centred cosine
    sim = torch.bmm(n, n.transpose(1, 2)).float()
    yx = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), -1).reshape(-1, 2)
    near = (torch.cdist(yx.float(), yx.float()) <= radius).to(f.device)
    top = sim.masked_fill(near[None], -2).topk(k, -1)
    idx = top.indices.reshape(b, -1, 1).expand(-1, -1, c)
    r = torch.gather(v, 1, idx).reshape(b, grid * grid, k, c).mean(2)
    r = r.transpose(1, 2).reshape(b, c, grid, grid)
    return F.interpolate(r, size=(g, g), mode="bilinear", align_corners=True) if g != grid else r


def head_input(f, kind, cache=None):
    """Assemble the head input from frozen features f (B, C, g, g); all blocks are label-free
    functions of the single image."""
    cache = {} if cache is None else cache
    out = []
    for block in kind.split("+"):
        key = (block, f.shape[-1])
        if key not in cache:
            if block == "raw":
                v = f
            elif block == "center":      # remove the image-level feature offset
                v = f - f.mean((2, 3), keepdim=True)
            elif block == "inorm":       # remove offset and per-channel scale
                v = (f - f.mean((2, 3), keepdim=True)) / (f.std((2, 3), keepdim=True) + 0.1)
                v = v * f.std()
            elif block == "selfref":     # residual to similar patches of the same image
                v = f - self_reference(f)
            else:
                raise ValueError(block)
            cache[key] = v
        out.append(cache[key])
    return out[0] if len(out) == 1 else torch.cat(out, 1)


def mix_style(f, p):
    """MixStyle (Zhou et al., ICLR 2021) on the frozen features of a training batch."""
    if torch.rand(()) > p:
        return f
    mu, sd = f.mean((2, 3), keepdim=True), f.std((2, 3), keepdim=True) + 1e-6
    lam = torch.distributions.Beta(0.1, 0.1).sample((len(f), 1, 1, 1)).to(f.device)
    perm = torch.randperm(len(f), device=f.device)
    return (f - mu) / sd * (lam * sd + (1 - lam) * sd[perm]) + lam * mu + (1 - lam) * mu[perm]


class ShuffleDiscriminator(nn.Module):
    """SuperSimpleNet discriminator (absolute readout) on 32x32 tokens whose segmentation
    branch predicts 2x2 sub-cells per token. Same map resolution as the original 64x64 head at
    about a quarter of its cost, because features are not interpolated first."""

    def __init__(self, dim, hidden=1024):
        super().__init__()
        self.seg = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2, inplace=True),
                                 nn.Conv2d(hidden, 4, 1, bias=False))
        self.dec_head = nn.Sequential(nn.Conv2d(dim + 4, 128, 5, padding="same"), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.fc_score = nn.Linear(128 * 2 + 2, 1)
        self.apply(init_weights)

    def get_params(self):
        return self.seg.parameters(), [*self.dec_head.parameters(), *self.fc_score.parameters()]

    def forward(self, seg_features, cls_features):
        cells = self.seg(seg_features)
        amap = F.pixel_shuffle(cells, 2)
        d, m = self.dec_head(torch.cat((cls_features, cells.detach()), 1)), amap.detach()
        z = torch.cat((d.amax((2, 3)), d.mean((2, 3)), m.amax((2, 3)), m.mean((2, 3))), 1)
        return amap, self.fc_score(z)[:, 0]


class Head(nn.Module):
    def __init__(self, spec: HeadSpec, in_dim):
        super().__init__()
        self.spec = spec
        self.adaptor = FeatureAdaptor(projection_dim=in_dim * len(spec.input.split("+")), out_dim=spec.adapt_dim)
        if spec.shuffle:
            assert spec.score_mode == "abs"
            self.disc = ShuffleDiscriminator(spec.adapt_dim)
        else:
            self.disc = Discriminator(projection_dim=spec.adapt_dim, hidden_dim=1024,
                                      feature_w=spec.grid, feature_h=spec.grid,
                                      config={"score_mode": spec.score_mode, "stop_grad": True})

    def forward(self, feats, cache=None):
        if self.training and self.spec.mixstyle:
            feats, cache = mix_style(feats, self.spec.mixstyle), None
        a = self.adaptor(head_input(feats, self.spec.input, cache))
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
