import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.set_num_threads(6)
from torch.utils.flop_counter import FlopCounterMode
from train import build_config
from model.supersimplenet import SuperSimpleNet
CFGS = [(Path(p).stem, p) for p in sys.argv[1:] or ['configs/variety_e7_val.yaml']]
for k,p in CFGS:
    c = build_config('realiad_residual', config_path=p, verbose=False)
    m = SuperSimpleNet(image_size=c['image_size'], config=c).eval()
    m.feature_extractor._logged_stats=True
    x = torch.randn(1,3,*c['image_size'])
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        m(x)
    tot = fc.get_total_flops()
    fcb = FlopCounterMode(display=False)
    with fcb, torch.no_grad():
        m.feature_extractor(x)
    bb = fcb.get_total_flops()
    print(f"{k:6s} @{c['image_size'][0]:4d} total {tot/1e9:8.2f} GFLOPs  backbone {bb/1e9:8.2f}  head {(tot-bb)/1e9:7.2f}")
