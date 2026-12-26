import math
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import MultiStepLR, LRScheduler
from torchvision.transforms import GaussianBlur

from common.perlin_noise import rand_perlin_2d
from .feature_extractor import FeatureExtractor
from .reference_bank import ReferenceBank


class SuperSimpleNet(nn.Module):
    """
    SuperSimpleNet model

    Args:
        image_size: tuple with image dims (h, w)
        config: dict with model properties
    """

    def __init__(self, image_size: tuple[int, int], config):
        super().__init__()
        self.image_size = image_size
        self.config = config
        self.feature_extractor = FeatureExtractor(
            backbone=config.get("backbone", "wide_resnet50_2"),
            layers=config.get("layers", ["layer2", "layer3"]),
            patch_size=config.get("patch_size", 3),
            image_size=image_size,
            feature_norm=config.get("feature_norm", "none"),
            feature_norm_scale=config.get("feature_norm_scale", 1.0),
            layer_norm=config.get("layer_norm", "none"),
            layer_norm_scale=config.get("layer_norm_scale", 1.0),
            fusion_upsample=config.get("fusion_upsample", True),
            aux_backbone=config.get("aux_backbone"),
            aux_layers=config.get("aux_layers"),
        )
        # feature channels, height and width
        fc, fh, fw = self.feature_extractor.feature_dim
        self.fh = fh
        self.fw = fw
        self.adapt_cls_feat = config.get("adapt_cls_feat", False)
        # adapt_dim: width of the shared adapted representation. None = keep the
        # backbone width (the original SuperSimpleNet behaviour, a square C->C map).
        # A rank-reducing 768->384 map is the only change in this study that can
        # structurally shrink how much product identity the shared representation
        # carries -- a full-rank linear map cannot, which is why the product-ID
        # linear probe sat at exactly 1.0000 in every run up to B3.
        adapt_dim = config.get("adapt_dim") or fc
        if adapt_dim != fc and not self.adapt_cls_feat:
            raise SystemExit(
                f"adapt_dim={adapt_dim} != backbone dim {fc} requires "
                "adapt_cls_feat=true: with the bypass open the image decoder reads "
                "the RAW {fc}-ch features while the seg head reads the adapted "
                "{adapt_dim}-ch ones, so the bottleneck would not constrain the "
                "image path at all (and Discriminator takes a single width)."
            )
        self.adapt_dim = adapt_dim
        self.feature_adaptor = FeatureAdaptor(projection_dim=fc, out_dim=adapt_dim)

        # self_sim: 2 kenh "patch nay co ban sao trong chinh anh do khong" (xem
        # SelfSimilarity). Tinh tren dac trung ĐÔNG BĂNG cua backbone -- khong hoc,
        # khong tham so -- roi noi vao dac trung da adapt truoc khi vao head. Nho vay
        # head co mot moc "binh thuong" lay TU CHINH ANH, khong can anh tham chieu.
        # self_sim_fuse: tron ban do doc-nhat vao anomaly map LUC SUY LUAN, khong can
        # train lai. Do tren 30 anh loi cua san pham chua thay (E7 Variety ep4):
        #     map da train          P-AUROC 0.815  AP-loc 0.171  dinh trung GT 40%
        #     doc-nhat thuan        P-AUROC 0.753  AP-loc 0.057  dinh trung GT 27%
        #     trung binh hai cai    P-AUROC 0.858  AP-loc 0.279  dinh trung GT 47%
        # AP-loc tang 63%. Hai tin hieu bo sung nhau: head biet "trong co giong loi
        # khong", doc-nhat biet "cho nay co lap lai o dau khac khong". Diem ANH khong
        # cai thien (0.710 -> 0.693) nen chi tron vao MAP, khong dung cho score.
        self.self_sim_fuse = float(config.get("self_sim_fuse", 0.0))
        self.self_sim = None
        if config.get("self_sim", False) or self.self_sim_fuse > 0:
            self.self_sim = SelfSimilarity(
                k=config.get("self_sim_k", 8),
                exclude=config.get("self_sim_exclude", 2),
                grid=config.get("self_sim_grid", 32),
            )
            if config.get("self_sim", False):
                adapt_dim = adapt_dim + 2

        # Reference-relative mode (see model/reference_bank.py): the heads are fed
        # f(x) - f(nearest normal reference) instead of f(x). What they learn then
        # describes a deviation rather than one product's appearance, so a single
        # model transfers to products never seen during training.
        self.use_residual = config.get("use_residual", False)
        self.reference_bank = ReferenceBank() if self.use_residual else None

        self.discriminator = Discriminator(
            projection_dim=adapt_dim,
            hidden_dim=1024,
            feature_w=fw,
            feature_h=fh,
            config=config,
        )

        # X77 hyper_w (ADPretrain arXiv 2511.05245, norm-hypersphere term only): train-time
        # projector on the seg features; pseudo-Huber norm of its output is pulled <=r for
        # normal pixels, pushed >=r' for defect pixels. TWO deliberate deviations from the
        # paper: (a) no residual-to-reference input (we are no-ref) -- this is a DIFFERENT
        # hypothesis ("erase product identity in adapted space"), their transfer numbers do
        # not carry over; (b) angle term dropped (needs augmented pairs + O(N^2)).
        # Projector is unused at inference -> zero FPS cost, no-ref preserved.
        self.hyper_w = float(config.get("hyper_w", 0.0))
        self.hyper_proj = None
        self.last_seg_feats = None
        if self.hyper_w > 0:
            self.hyper_proj = torch.nn.Conv2d(adapt_dim, 128, kernel_size=1)
            # fixed output scale so median pseudo-Huber norm at init sits between
            # r=0.4 and r'=1.15 (raw adapted feats are RMS-scaled x5.4554, and the loss
            # has an e^d factor that overflows without this). Measured on a real 512^2
            # batch at init: median n = 38.3 at scale 1 -> scale 0.04 gives median 0.86.
            self.hyper_scale = 0.04

        self.anomaly_generator = AnomalyGenerator(
            noise_mean=0,
            noise_std=config.get("noise_std", 0.015),
            feature_w=fw,
            feature_h=fh,
            f_dim=fc,
            config=config,
        )
        self.anomaly_map_generator = AnomalyMapGenerator(
            output_size=image_size, sigma=4
        )

    def forward(
        self,
        images: Tensor,
        mask: Tensor = None,
        label: Tensor = None,
        ref_features: Tensor = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        # feature extraction, upscaling and neigh. aggregation
        # [B, F_dim, H, W]
        features = self.feature_extractor(images)

        if self.use_residual:
            if ref_features is None:
                raise ValueError(
                    "use_residual=True requires ref_features (K, F_dim, H, W) "
                    "extracted from normal reference images of the same product."
                )
            self.reference_bank.build(ref_features)
            features = self.reference_bank(features)

        adapted = self.feature_adaptor(features)
        uniq = self.self_sim(features) if self.self_sim is not None else None
        if uniq is not None and self.config.get("self_sim", False):
            adapted = torch.cat((adapted, uniq), dim=1)

        seg_feats = adapted
        if self.adapt_cls_feat:
            # ICPR SuperSimpleNet - cls and seg both use adapted feat
            cls_feats = adapted
        else:
            # extension SuperSimpleNet - adapt only seg feats
            cls_feats = features

        if self.training:
            # add noise to features
            if self.config["noise"]:
                # also returns adjusted labels and masks
                if self.adapt_cls_feat:
                    # ICPR SuperSimpleNet - add noise to adapted only (since non-adapted are not used)
                    _, noised_adapt, mask, label = self.anomaly_generator(
                        features=None, adapted=adapted, mask=mask, labels=label
                    )
                    seg_feats = noised_adapt
                    cls_feats = noised_adapt
                else:
                    # extension of SuperSimpleNet - add (same) noise to adapted and features
                    noised_feat, noised_adapt, mask, label = self.anomaly_generator(
                        features=features, adapted=adapted, mask=mask, labels=label
                    )
                    seg_feats = noised_adapt
                    cls_feats = noised_feat

            # stashed for the X77 hyper loss (train.py reads it); None when off
            self.last_seg_feats = seg_feats if self.hyper_proj is not None else None

            anomaly_map, anomaly_score = self.discriminator(
                seg_features=seg_feats, cls_features=cls_feats
            )
            return anomaly_map, anomaly_score, mask, label
        else:
            anomaly_map, anomaly_score = self.discriminator(
                seg_features=seg_feats, cls_features=cls_feats
            )

            if self.self_sim_fuse > 0 and uniq is not None:
                # KHONG chuan hoa lai map da train theo tung anh. Do duoc: chuan hoa
                # min-max theo anh lam AP-loc gop tren val-20 tut 0.476 -> 0.303, vi no
                # ep MOI anh trai het [0,1] nen mot anh gan sach cung co pixel bang 1 va
                # thu tu giua cac anh bi pha. Ban do doc-nhat von da nam trong [0,1]
                # (1 - cosine) nen tron thang duoc, giu nguyen thang do goc cua map.
                w = self.self_sim_fuse
                a = torch.sigmoid(anomaly_map)
                u = uniq[:, :1].clamp(0, 1)
                mixed = ((1 - w) * a + w * u).clamp(1e-6, 1 - 1e-6)
                anomaly_map = torch.log(mixed / (1 - mixed))

            anomaly_map = self.anomaly_map_generator(anomaly_map)

            return anomaly_map, anomaly_score

    def get_optimizers(self) -> tuple[Optimizer, LRScheduler]:
        seg_params, dec_params = self.discriminator.get_params()
        adapt_params = list(self.feature_adaptor.parameters())
        if self.hyper_proj is not None:
            # projector must be optimized or it stays a frozen random matrix
            adapt_params += list(self.hyper_proj.parameters())
        optim = AdamW(
            [
                {
                    "params": adapt_params,
                    "lr": self.config["adapt_lr"],
                },
                {
                    "params": seg_params,
                    "lr": self.config["seg_lr"],
                    "weight_decay": 0.00001,
                },
                {
                    "params": dec_params,
                    "lr": self.config["dec_lr"],
                    "weight_decay": 0.00001,
                },
            ]
        )
        sched = MultiStepLR(
            optim,
            milestones=[int(self.config["epochs"] * 0.8), int(self.config["epochs"] * 0.9)],
            gamma=self.config["gamma"],
        )

        return optim, sched

    def save_model(self, path: Path):
        path.mkdir(exist_ok=True, parents=True)
        state_dict = self.state_dict()
        # exclude feat extractor since it's pretrained
        saving_state_dict = OrderedDict(
            {
                n: k
                for n, k in state_dict.items()
                if not n.startswith("feature_extractor")
            }
        )

        torch.save(saving_state_dict, path / "weights.pt")

    def load_model(self, path, map_location="cpu"):
        print(f"Loading model: {path}")
        # map_location keeps GPU-trained checkpoints loadable on a CPU-only host
        # (the caller moves the model to its device afterwards anyway).
        ckpt = torch.load(path, map_location=map_location)
        # X67: skip shape-mismatched entries (e.g. contrast fc [1,130] vs abs fc
        # [1,258]) instead of crashing -- those layers keep their fresh init.
        own = self.state_dict()
        dropped = [k for k, v in ckpt.items() if k in own and own[k].shape != v.shape]
        for k in dropped:
            print(f"  [load_model] shape mismatch, keeping fresh init: {k} "
                  f"ckpt{tuple(ckpt[k].shape)} != model{tuple(own[k].shape)}")
            del ckpt[k]
        self.load_state_dict(ckpt, strict=False)


def init_weights(m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)


class FeatureAdaptor(nn.Module):
    def __init__(self, projection_dim: int, out_dim: int | None = None):
        super().__init__()
        # linear layer equivalent; out_dim < projection_dim makes it a bottleneck
        self.projection = nn.Conv2d(
            in_channels=projection_dim,
            out_channels=out_dim or projection_dim,
            kernel_size=1,
            stride=1,
        )
        self.apply(init_weights)

    def forward(self, features: Tensor) -> Tensor:
        return self.projection(features)


def _norm(kind: str, channels: int) -> nn.Module:
    """Normalisation used inside the discriminator.

    SuperSimpleNet ships with BatchNorm2d. BN's running statistics are an average
    over whatever products happened to be in the training batches, which is a poor
    fit for a head that must generalise to products it never saw (AdaBN on the
    holdout set moved pcb by +0.017, so the effect is real if small). GroupNorm
    normalises per sample and is the common choice in the frozen-backbone AD
    literature (Dinomaly, ADPretrain, DPDiff-AD all use LayerNorm-family norms).
    """
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        return nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)
    raise ValueError(f"unknown head_norm {kind!r}; use bn|gn")


def _conv_block(in_chanels, out_chanels, kernel_size, padding="same", norm="bn"):
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_chanels,
            out_channels=out_chanels,
            kernel_size=kernel_size,
            padding=padding,
        ),
        _norm(norm, out_chanels),
        nn.ReLU(inplace=True),
    )


class Discriminator(nn.Module):
    def __init__(
        self, projection_dim: int, hidden_dim: int, feature_w, feature_h, config
    ):
        super().__init__()
        self.fw = feature_w
        self.fh = feature_h
        self.stop_grad = config.get("stop_grad", False)
        head_norm = config.get("head_norm", "bn")
        # dec_pool: how the 128-ch decoder map is collapsed to a vector.
        #   "avgmax" (SSN original): AdaptiveAvg + AdaptiveMax -> 256
        #   "attn":   learned attention pooling (1 query, softmax over 64x64) -> 128,
        #             + max -> 256. Lets the image score attend to the defect region
        #             instead of averaging it away with 4000 normal cells.
        self.dec_pool = config.get("dec_pool", "avgmax")

        # X76 conf_head (AnomalyVFM, arXiv 2601.20524): seg head emits a 2nd channel z;
        # C = sigmoid(-z) down-weights ambiguous pixels in the seg loss, +0.1*softplus(z)
        # (= -0.1*log C) keeps C from collapsing. Channel 0 stays the anomaly map, so
        # every downstream consumer (dec_head, pooling, inference) is untouched.
        self.conf_head = config.get("conf_head", False)

        # 1x1 conv - linear layer equivalent
        self.seg = nn.Sequential(
            nn.Conv2d(
                in_channels=projection_dim,
                out_channels=hidden_dim,
                kernel_size=1,
                stride=1,
            ),
            _norm(head_norm, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                in_channels=hidden_dim,
                out_channels=2 if self.conf_head else 1,
                kernel_size=1,
                stride=1,
                bias=False,
            ),
        )

        self.dec_head = _conv_block(
            in_chanels=projection_dim + 1, out_chanels=128, kernel_size=5, norm=head_norm
        )
        if self.dec_pool == "attn":
            self.attn_score = nn.Conv2d(128, 1, kernel_size=1)

        self.map_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.map_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

        self.dec_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.dec_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

        # score_mode: how the image score is formed from the head outputs.
        #   "abs" (SSN original): Linear([dec_max, dec_avg, map_max, map_avg]) -- reads
        #        ABSOLUTE feature magnitudes, so it encodes "how anomalous-looking is this
        #        product in general". Measured consequence: the mean score of GOOD parts
        #        spans 0.03 (grid) to 0.86 (cable) across products -- a spread of 0.83,
        #        larger than the good-vs-defect gap (0.03-0.40). That is what makes a
        #        fixed threshold unusable on an unseen product.
        #   "contrast": every input to fc_score is a DIFFERENCE computed inside the same
        #        image, so any per-product additive offset cancels by construction:
        #            dec_max - dec_avg           (128)  channel contrast
        #            map_top1% - map_median      (1)    "is any region unlike the rest?"
        #            map_max   - map_median      (1)
        #        The model is trained with this readout, so the head learns to make the
        #        contrast informative instead of us patching it on at inference.
        #   "hybrid": GIU CA HAI duong. Do duoc tren MVTec: doi tu "abs" sang "contrast"
        #        lam wood +0.192, toothbrush +0.042, tile +0.021 (be mat dong nhat -- loi
        #        tao tuong phan la) NHUNG hazelnut -0.111, pill -0.070, cable -0.065,
        #        screw -0.064 (vat the nhieu cau truc noi tai -- von da tuong phan cao
        #        khi BINH THUONG, nen tuong phan khong con phan biet duoc). Hai nhom can
        #        hai loai tin hieu khac nhau, nen dua ca hai vao va de fc_score tu chon:
        #            dec_max - dec_avg (128) | dec_avg (128) | top1%-med | max-med
        self.score_mode = config.get("score_mode", "abs")
        n_in = {"abs": 128 * 2 + 2, "contrast": 128 + 2, "hybrid": 128 * 2 + 2}[self.score_mode]
        self.fc_score = nn.Linear(in_features=n_in, out_features=1)

        self.apply(init_weights)

        # X64: optional hidden layer before fc_score (n_in -> GELU -> n_in -> 1).
        # Created AFTER apply(init_weights) so the identity init survives: the
        # head starts as the plain-Linear checkpoint and only learns the deviation.
        self.inter_cls = None
        if config.get("cls_hidden"):
            self.inter_cls = nn.Linear(n_in, n_in)
            nn.init.eye_(self.inter_cls.weight)
            nn.init.zeros_(self.inter_cls.bias)

    def get_params(self):
        seg_params = self.seg.parameters()
        dec_params = list(self.dec_head.parameters()) + list(self.fc_score.parameters())
        if self.inter_cls is not None:
            dec_params += list(self.inter_cls.parameters())
        return seg_params, dec_params

    def forward(
        self, seg_features: Tensor, cls_features: Tensor
    ) -> tuple[Tensor, Tensor]:
        # get anomaly map from seg head
        map = self.seg(seg_features)
        self.last_conf = None
        if self.conf_head:
            self.last_conf = map[:, 1:2]
            map = map[:, 0:1]

        map_dec_copy = map
        if self.stop_grad:
            map_dec_copy = map_dec_copy.detach()
        # dec conv layer takes feat + map
        mask_cat = torch.cat((cls_features, map_dec_copy), dim=1)
        dec_out = self.dec_head(mask_cat)

        dec_max = self.dec_max_pool(dec_out)
        if self.dec_pool == "attn":
            b, c, h, w = dec_out.shape
            w_attn = torch.softmax(self.attn_score(dec_out).reshape(b, 1, h * w), dim=-1)
            dec_avg = (dec_out.reshape(b, c, h * w) * w_attn).sum(-1).reshape(b, c, 1, 1)
        else:
            dec_avg = self.dec_avg_pool(dec_out)

        map_max = self.map_max_pool(map)
        if self.stop_grad:
            map_max = map_max.detach()

        map_avg = self.map_avg_pool(map)
        if self.stop_grad:
            map_avg = map_avg.detach()

        if self.score_mode in ("contrast", "hybrid"):
            b = map.shape[0]
            flat = map.reshape(b, -1)
            if self.stop_grad:
                flat = flat.detach()
            k = max(1, int(round(0.01 * flat.shape[1])))
            top1 = flat.topk(k, dim=1).values.mean(dim=1).reshape(b, 1, 1, 1)
            med = flat.median(dim=1).values.reshape(b, 1, 1, 1)
            if self.score_mode == "hybrid":
                dec_cat = torch.cat(
                    (dec_max - dec_avg, dec_avg, top1 - med, map_max - med), dim=1
                ).squeeze(dim=(2, 3))
            else:
                # all three blocks are within-image differences -> product offset cancels
                dec_cat = torch.cat(
                    (dec_max - dec_avg, top1 - med, map_max - med), dim=1
                ).squeeze(dim=(2, 3))
        else:
            # final dec layer: conv channel max and avg and map max and avg
            dec_cat = torch.cat((dec_max, dec_avg, map_max, map_avg), dim=1).squeeze(
                dim=(2, 3)
            )
        if self.inter_cls is not None:
            dec_cat = F.gelu(self.inter_cls(dec_cat))
        score = self.fc_score(dec_cat).squeeze(dim=1)

        return map, score


def _per_image_minmax(x: Tensor) -> Tensor:
    """Chuan hoa min-max theo TUNG anh bang phan vi 1/99.9 (ben voi diem le).

    Dung phan vi trong CHINH anh do nen khong can anh tham chieu va khong can hieu
    chuan -- dung tinh chat lam cho phep tron nay trien khai duoc o che do no-ref.
    """
    b = x.shape[0]
    f = x.reshape(b, -1)
    lo = torch.quantile(f, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(f, 0.999, dim=1, keepdim=True)
    return ((f - lo) / (hi - lo).clamp(min=1e-9)).clamp(0, 1).reshape_as(x)


class SelfSimilarity(nn.Module):
    """Do "patch nay co ban sao o cho khac trong CHINH anh do khong".

    Vi sao: khong co anh tham chieu, thong tin duy nhat con lai ve "binh thuong la gi"
    nam trong chinh buc anh. Cau truc binh thuong LAP LAI -- ren oc, mat luoi, soi vai,
    rang khoa keo, be mat dong nhat -- con mot vet nut / lo thung / vet ban thi KHONG co
    ban sao o dau khac. Nen do doc nhat cua tung patch so voi cac patch khac trong cung
    anh la mot moc "binh thuong" khong can ref, khong can text, tinh duoc tu MOT anh.

    Day la co che ma MuSc / PA-CLIP dung nhung ho phai co CA BATCH anh test; o day no
    duoc tinh trong pham vi mot anh nen chay duoc voi tung san pham roi le.

    Ra 2 kenh:
        1 - mean(top-k cosine voi cac patch khac)   -> doc nhat "mem"
        1 - max(cosine voi cac patch khac)          -> doc nhat "cung"
    Loai tru patch chinh no va cac patch ke ben (ban kinh `exclude`), neu khong thi moi
    patch deu tu khop voi hang xom cua no va tin hieu bang 0 o khap noi.

    Khong co tham so hoc. Chi phi o luoi 32x32: 1024x1024x384 ~ 0.8 GFLOP.
    """

    def __init__(self, k: int = 8, exclude: int = 2, grid: int | None = None):
        super().__init__()
        self.k = k
        self.exclude = exclude
        self.grid = grid          # tinh o luoi nay roi phong to (None = giu nguyen)

    def forward(self, feat: Tensor) -> Tensor:
        b, c, h, w = feat.shape
        x = feat
        if self.grid and (h > self.grid or w > self.grid):
            x = F.interpolate(x, size=(self.grid, self.grid), mode="bilinear",
                              align_corners=True)
        _, _, gh, gw = x.shape
        n = gh * gw
        v = x.reshape(b, c, n).transpose(1, 2)                     # B,N,C
        v = F.normalize(v, dim=-1)
        sim = torch.bmm(v, v.transpose(1, 2))                      # B,N,N cosine

        # che patch chinh no + hang xom trong ban kinh `exclude`
        yy, xx = torch.meshgrid(
            torch.arange(gh, device=feat.device),
            torch.arange(gw, device=feat.device),
            indexing="ij",
        )
        pos = torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=1).float()   # N,2
        d = torch.cdist(pos, pos)                                  # N,N
        near = (d <= self.exclude).unsqueeze(0)
        sim = sim.masked_fill(near, -1.0)

        k = min(self.k, n - 1)
        top = sim.topk(k, dim=-1).values                           # B,N,k
        uniq_soft = 1.0 - top.mean(-1)
        uniq_hard = 1.0 - top[..., 0]
        out = torch.stack((uniq_soft, uniq_hard), dim=1).reshape(b, 2, gh, gw)
        if (gh, gw) != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=True)
        return out


class AnomalyGenerator(nn.Module):
    def __init__(
        self,
        noise_mean: float,
        noise_std: float,
        feature_h: int,
        feature_w: int,
        f_dim: int,
        config: dict,
        perlin_range: tuple[int, int] = (0, 6),
    ):
        super().__init__()

        self.noise_mean = noise_mean
        self.noise_std = noise_std

        self.min_perlin_scale = perlin_range[0]
        self.max_perlin_scale = perlin_range[1]

        self.height = feature_h
        self.width = feature_w
        self.f_dim = f_dim

        self.config = config

        self.perlin_height = self.next_power_2(self.height)
        self.perlin_width = self.next_power_2(self.width)

    @staticmethod
    def next_power_2(num):
        return 1 << (num - 1).bit_length()

    def generate_perlin(self, batches) -> Tensor:
        """
        Generate 2d perlin noise masks with dims [b, 1, self.h, self.w]

        Args:
            batches: number of batches (different masks)

        Returns:
            tensor with b perlin binarized masks
        """
        perlin = []
        for _ in range(batches):
            perlin_scalex = (
                2
                ** (
                    torch.randint(
                        self.min_perlin_scale, self.max_perlin_scale, (1,)
                    ).numpy()[0]
                )
            )
            perlin_scaley = (
                2
                ** (
                    torch.randint(
                        self.min_perlin_scale, self.max_perlin_scale, (1,)
                    ).numpy()[0]
                )
            )

            perlin_noise = rand_perlin_2d(
                (self.perlin_height, self.perlin_width), (perlin_scalex, perlin_scaley)
            )
            # original is power of 2 scale, so fit to our size
            perlin_noise = F.interpolate(
                perlin_noise.reshape(1, 1, self.perlin_height, self.perlin_width),
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=False,
            )
            threshold = self.config["perlin_thr"]
            # binarize
            perlin_thr = torch.where(perlin_noise > threshold, 1, 0)

            chance_anomaly = torch.rand(1).numpy()[0]
            if chance_anomaly > 0.5:
                if self.config["no_anomaly"] == "full":
                    # entire image is anomaly
                    perlin_thr = torch.ones_like(perlin_thr)
                elif self.config["no_anomaly"] == "empty":
                    # no anomaly
                    perlin_thr = torch.zeros_like(perlin_thr)
                # if none -> don't add

            perlin.append(perlin_thr)
        return torch.cat(perlin)

    def forward(
        self, features: Tensor | None, adapted: Tensor, mask: Tensor, labels: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, _, h, w = mask.shape

        # duplicate
        adapted = torch.cat((adapted, adapted))
        mask = torch.cat((mask, mask))
        labels = torch.cat((labels, labels))
        # extended ssn case where cls gets non-adapted
        if features is not None:
            features = torch.cat((features, features))

        noise = torch.normal(
            mean=self.noise_mean,
            std=self.noise_std,
            size=adapted.shape,
            device=adapted.device,
            requires_grad=False,
        )

        # mask indicating which regions will have noise applied
        # [B * 2, 1, H, W] initial all masked as anomalous
        noise_mask = torch.ones(
            b * 2, 1, h, w, device=adapted.device, requires_grad=False
        )

        if not self.config["bad"]:
            # reshape so it can be multiplied
            masking_labels = labels.reshape(b * 2, 1, 1, 1)
            # if option w/o bad, don't apply additional to bad (label=1 -> bad)
            noise_mask = noise_mask * (1 - masking_labels)

        if not self.config["overlap"]:
            # if no overlap, don't apply to already anomalous regions (mask=1 -> bad)
            noise_mask = noise_mask * (1 - mask)

        if self.config["perlin"]:
            # [B * 2, 1, H, W]
            perlin_mask = self.generate_perlin(b * 2).to(adapted.device)
            # if perlin only apply where perlin mask is 1
            noise_mask = noise_mask * perlin_mask
        else:
            # if not perlin, original SN strategy: don't apply to first half of samples
            noise_mask[:b, ...] = 0

        # update gt mask
        mask = mask + noise_mask
        # binarize
        mask = torch.where(mask > 0, 1, 0)

        # make new labels. 1 if any part of maks is 1, 0 otherwise
        new_anomalous = mask.reshape(b * 2, -1).any(dim=1).type(torch.float32)
        labels = labels + new_anomalous
        # binarize
        labels = torch.where(labels > 0, 1, 0)

        # apply masked noise
        perturbed_adapt = adapted + noise * noise_mask
        if features is not None:
            perturbed_feat = features + noise * noise_mask
        else:
            perturbed_feat = None

        return perturbed_feat, perturbed_adapt, mask, labels


class AnomalyMapGenerator(nn.Module):
    def __init__(self, output_size: tuple[int, int], sigma: float):
        super().__init__()
        self.size = output_size
        kernel_size = 2 * math.ceil(3 * sigma) + 1
        self.blur = GaussianBlur(kernel_size=kernel_size, sigma=4)

    def forward(self, input: Tensor) -> Tensor:
        # upscale & smooth
        anomaly_map = F.interpolate(input, size=self.size, mode="bilinear")
        anomaly_map = self.blur(anomaly_map)
        return anomaly_map
