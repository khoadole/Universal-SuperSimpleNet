import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.set_num_threads(4)
from train import build_config
from model.supersimplenet import SuperSimpleNet
CFGS = {Path(p).stem: p for p in sys.argv[1:] or ['configs/variety_e7_val.yaml']}
for k,p in CFGS.items():
    c = build_config('realiad_residual', config_path=p, verbose=False)
    m = SuperSimpleNet(image_size=c['image_size'], config=c)
    bb = sum(x.numel() for x in m.feature_extractor.parameters())
    head = sum(x.numel() for n,x in m.named_parameters() if not n.startswith('feature_extractor'))
    ad = sum(x.numel() for x in m.feature_adaptor.parameters())
    seg = sum(x.numel() for x in m.discriminator.seg.parameters())
    dec = sum(x.numel() for x in m.discriminator.dec_head.parameters())
    print(f"{k:12s} {c['backbone'].replace('timm:',''):42s} L={str(c['layers']):10s} @{c['image_size'][0]:4d} "
          f"C={m.feature_extractor.feature_dim[0]:5d} grid={m.fh:3d} adapt={m.adapt_dim:5d} "
          f"| frozen {bb/1e6:6.2f}M  learn {head:>9,}  (ad {ad:>8,} seg {seg:>8,} dec {dec:>9,})")
