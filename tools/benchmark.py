"""Cost of one image: parameters, multiply-adds, latency and peak memory (batch 1, mixed precision).

    python tools/benchmark.py --out results/final/cost.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn.gpu import log_gpu                      # noqa: E402
from ussn.heads import Backbone, Head, HeadSpec   # noqa: E402


@torch.no_grad()
def cost(backbone, k, n=200):
    torch.cuda.empty_cache()
    bb = Backbone(backbone).cuda()
    heads = [Head(HeadSpec(f"h{i}"), bb.dim).cuda().eval() for i in range(k)]
    x = torch.randn(1, 3, 512, 512, device="cuda")

    def run():
        f = bb(x)[64]
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.stack([h(f, None)[1] for h in heads]).mean(0)
    with FlopCounterMode(display=False) as fc:
        run()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(n + 30):
        torch.cuda.synchronize()
        t = time.perf_counter()
        run()
        torch.cuda.synchronize()
        if i >= 30:
            ms.append(1000 * (time.perf_counter() - t))
    ms.sort()
    m = lambda mods: sum(p.numel() for h in mods for p in h.parameters()) / 1e6   # noqa: E731
    return {"backbone_M": m([bb]), "heads_M": m(heads), "GMACs": fc.get_total_flops() / 2e9, "ms": ms[len(ms) // 2],
            "ms_p90": ms[int(.9 * len(ms))], "peak_MB": torch.cuda.max_memory_allocated() / 2**20}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a, t0 = ap.parse_args(), time.time()
    res = {"gpu": torch.cuda.get_device_name(0)}
    for b in ("wrn50", "dinov3_s", "dinov3_b"):
        for k in (1, 4):
            res[f"{b}-K{k}"] = cost(b, k)
            print(b, k, {q: round(v, 2) for q, v in res[f"{b}-K{k}"].items()}, flush=True)
    log_gpu("benchmark", "eval", time.time() - t0)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
