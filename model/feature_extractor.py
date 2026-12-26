import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor
from torchvision.models.feature_extraction import create_feature_extractor

from importlib import import_module


class FeatureExtractor(nn.Module):
    def __init__(
        self,
        backbone: str,
        layers: list[str],
        patch_size: int,
        image_size: tuple[int, int],
        feature_norm: str = "none",
        feature_norm_scale: float = 1.0,
        layer_norm: str = "none",
        layer_norm_scale: float = 1.0,
        fusion_upsample: bool = True,
        aux_backbone: str | None = None,
        aux_layers: list[int] | None = None,
        timm_kwargs: dict | None = None,
    ):
        super().__init__()
        self.layers = layers
        self.backbone_name = backbone
        # N1: per-image RMS normalisation of the whole feature map.
        #
        # Measured on Real-IAD: a product's feature mean and std scale together
        # (mean/std constant to +-3.5% while the absolute scale varies 2.0x across
        # holdout products), so the inter-product nuisance is a SINGLE scalar gain,
        # not a change of distribution shape. Dividing by the map's RMS removes
        # exactly that scalar and nothing else -- relative channel magnitudes,
        # spatial structure, feature direction and per-patch norm all survive.
        # Per-patch L2 would additionally destroy patch norm, which is itself an
        # anomaly cue, so it is deliberately NOT what this does.
        #
        # feature_norm_scale multiplies back a fixed constant (the training-set mean
        # per-image RMS) so the GLOBAL feature scale is preserved and only the
        # per-product VARIATION is removed. Without it the features shrink ~5x, which
        # shifts the effective learning rate and would confound the ablation.
        #
        # Applied here rather than in SuperSimpleNet.forward() so that every call
        # site -- training, tools/eval_fewshot.py, the diagnostics -- gets it
        # automatically and cannot silently skip it.
        self.feature_norm = feature_norm
        self.feature_norm_scale = feature_norm_scale
        # layer_norm="rms": đưa TỪNG tầng về rms 1 TRƯỚC khi nối kênh.
        #
        # Vì sao cần: các tầng có thang lệch nhau hàng chục lần, nên phép cat thẳng
        # biến thành "chọn tầng to nhất". Đo trên ảnh Real-IAD thật @512:
        #   ConvNeXt-B  stage 0/1/2/3 rms = 0.11 / 0.12 / 7.39 / 0.26
        #       -> cặp [1,2] : stage 2 chiếm 99.99% năng lượng
        #       -> cặp [2,3] : stage 2 chiếm 99.9%
        #   ViT-S/16    block  8 / 11  rms = 3.12 / 28.86
        #       -> block 11 chiếm 98.8%
        # Nghĩa là MỌI cấu hình đã chạy (B4/E1/E2) thực chất là model MỘT tầng.
        #
        # feature_norm="rms" KHÔNG sửa được: nó chia cả tensor cho MỘT số vô hướng
        # nên tỉ lệ giữa các nửa giữ nguyên. Phải chuẩn hoá TRƯỚC khi cat.
        #
        # layer_norm_scale nhân lại một hằng số để giữ nguyên thang mà head vốn thấy
        # (rms 1 sẽ đổi learning rate hiệu dụng và làm nhiễu phép so sánh).
        self.layer_norm = layer_norm
        self.layer_norm_scale = layer_norm_scale
        self.fusion_upsample = fusion_upsample
        aux_layers = aux_layers or [1]
        # A zero scale multiplies every feature by 0: the head then emits a constant
        # and every metric collapses to chance (0.5 AUROC, 0.15 AUPRO). This happened
        # once when a generated config kept the placeholder 0.0 -- fail loudly instead.
        if layer_norm == "rms" and not layer_norm_scale > 0:
            raise ValueError(
                f"layer_norm=rms needs layer_norm_scale > 0, got {layer_norm_scale!r}. "
                "Run tools/measure_feature_rms.py --write on the training split first."
            )
        if feature_norm == "rms" and not feature_norm_scale > 0:
            raise ValueError(
                f"feature_norm=rms needs feature_norm_scale > 0, got {feature_norm_scale!r}."
            )
        # feature statistics are printed once on the first training forward, so a
        # mis-scaled noise_std (see AnomalyGenerator) is visible before a full run.
        self._logged_stats = False

        if backbone.startswith("timm:"):
            # timm backbones (e.g. "timm:convnext_base.dinov3_lvd1689m"); `layers`
            # holds stage indices instead of torchvision node names. features_only
            # returns feature maps ordered fine -> coarse, which is what forward()
            # expects (features[0] is the reference resolution).
            import timm

            self.feature_extractor = timm.create_model(
                backbone[len("timm:") :],
                pretrained=True,
                features_only=True,
                out_indices=tuple(layers),
                **(timm_kwargs or {}),
            )
        else:
            # try to get model from torchvision
            try:
                models = import_module("torchvision.models")
                backbone_class = getattr(models, backbone)
                model = backbone_class(weights="IMAGENET1K_V1")
            except AttributeError as e:
                print(f"Backbone {backbone} not found in torchvision.models.")
                raise AttributeError from e

            self.feature_extractor = create_feature_extractor(
                model, return_nodes=layers
            )

        # aux_backbone: a SECOND frozen backbone whose only job is spatial detail.
        #
        # Measured problem (30 random defects, 30 unseen products, E7 @512): the map
        # peak lands inside the ground-truth region for 58% of defects larger than 2%
        # of the image, 33% of defects 0.5-2%, and only 22% below 0.5% -- top-1%
        # precision 0.62 / 0.38 / 0.07. A patch-16 ViT at 512 has a 32x32 token grid,
        # so a 0.17%-area scratch occupies ~1.7 cells. The information is not lost in
        # the head; it never enters it.
        #
        # ConvNeXt stage 1 at 512 is a 128x128 map -- 4x finer than the ViT grid --
        # and costs only the first two stages. Fusing it with the ViT at 64x64 makes
        # the head's existing 64x64 grid carry real signal instead of interpolation.
        # Input resolution is unchanged at 512.
        self.aux_backbone_name = aux_backbone
        self.aux_extractor = None
        if aux_backbone:
            import timm
            name = aux_backbone[len("timm:"):] if aux_backbone.startswith("timm:") else aux_backbone
            self.aux_extractor = timm.create_model(
                name, pretrained=True, features_only=True, out_indices=tuple(aux_layers)
            )
            for prm in self.aux_extractor.parameters():
                prm.requires_grad_(False)

        self.pooler = nn.AvgPool2d(
            kernel_size=patch_size, stride=1, padding=patch_size // 2
        )
        self.feature_dim = self.get_feature_dim(image_size)

    @staticmethod
    def _as_list(features) -> list[Tensor]:
        """torchvision's create_feature_extractor returns a dict, timm a list."""
        if isinstance(features, dict):
            return list(features.values())
        return list(features)

    def forward(self, images: Tensor) -> Tensor:
        # extract features
        self.feature_extractor.eval()
        with torch.no_grad():
            features = self.feature_extractor(images)

        features = self._as_list(features)

        _, _, h, w = features[0].shape
        # fusion_upsample: SSN upsamples every layer to 2x the finest map before concat.
        # For WRN50's genuine pyramid (layer2 32x32 + layer3 16x16) that was a sensible
        # common grid. For a ViT both blocks are ALREADY the same token grid, so the x2
        # adds zero information while making the head 4x more expensive (16.1 -> ~4
        # GFLOPs at 512). Set false to concat at the native grid.
        th_, tw_ = (h * 2, w * 2) if self.fusion_upsample else (h, w)
        feature_map = []
        for layer in features:
            resized = F.interpolate(
                layer, size=(th_, tw_), mode="bilinear", align_corners=True
            )
            if self.layer_norm == "rms":
                rms_l = resized.pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-6).sqrt()
                resized = resized / rms_l
            elif self.layer_norm != "none":
                raise ValueError(f"Unknown layer_norm {self.layer_norm!r}; use none|rms")
            feature_map.append(resized)

        if self.aux_extractor is not None:
            self.aux_extractor.eval()
            with torch.no_grad():
                aux = self._as_list(self.aux_extractor(images))
            for layer in aux:
                # the aux map is FINER than the fusion grid, so this is a genuine
                # downsample (area-like) rather than the interpolation the x2 upsample
                # of the main branch performs.
                r = F.interpolate(layer, size=(th_, tw_), mode="bilinear", align_corners=True)
                if self.layer_norm == "rms":
                    r = r / r.pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-6).sqrt()
                else:
                    # main branch is unnormalised here, so put the aux branch on the
                    # same scale as the main features or the concat becomes "pick the
                    # larger half" -- the exact failure measured for multi-scale concat.
                    ref = feature_map[0]
                    r = r * (ref.pow(2).mean().add(1e-6).sqrt()
                             / r.pow(2).mean().add(1e-6).sqrt())
                feature_map.append(r)

        # channel-wise concat
        feature_map = torch.cat(feature_map, dim=1)
        if self.layer_norm == "rms":
            feature_map = feature_map * self.layer_norm_scale

        # neighboring patch aggregation
        feature_map = self.pooler(feature_map)

        if self.feature_norm == "rms":
            rms = feature_map.pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-6).sqrt()
            feature_map = feature_map * (self.feature_norm_scale / rms)
        elif self.feature_norm != "none":
            raise ValueError(f"Unknown feature_norm {self.feature_norm!r}; use none|rms")

        if not self._logged_stats:
            self._logged_stats = True
            shapes = [tuple(f.shape[1:]) for f in features]
            print(
                f"[backbone] {self.backbone_name} layers={self.layers}\n"
                f"[backbone]   stages: {shapes}\n"
                f"[backbone]   feature map: {tuple(feature_map.shape[1:])} "
                f"(grid {feature_map.shape[-2]}x{feature_map.shape[-1]}, "
                f"{feature_map.shape[1]} ch)\n"
                f"[backbone]   feature std={feature_map.std():.4f} "
                f"mean={feature_map.mean():+.4f} "
                f"-- noise_std must be scaled to this (WRN50 reference: 0.1140)"
            )

        return feature_map

    def get_feature_dim(self, image_shape: tuple[int, int]) -> tuple[int, int, int]:
        # dryrun
        self.feature_extractor.eval()
        with torch.no_grad():
            features = self._as_list(
                self.feature_extractor(torch.rand(1, 3, *image_shape))
            )
        # sum channels
        channels = sum(feature.shape[1] for feature in features)
        _, _, h, w = features[0].shape
        if self.aux_extractor is not None:
            self.aux_extractor.eval()
            with torch.no_grad():
                aux = self._as_list(self.aux_extractor(torch.rand(1, 3, *image_shape)))
            channels += sum(f.shape[1] for f in aux)
        m = 2 if self.fusion_upsample else 1
        return channels, h * m, w * m
