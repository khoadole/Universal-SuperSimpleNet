"""Rebuild splits/final_v2.json from the seeded rules of the protocol review (sections 3.1, 4.1)."""
import json
import random
from pathlib import Path

s = json.loads(Path("splits/split_120_20_20.json").read_text())
order = sorted(s["train"])
random.Random(20261113).shuffle(order)
realiad = ("audiojack bottle_cap button_battery end_cap eraser fire_hood mint mounts pcb phone_battery plastic_nut "
           "plastic_plug porcelain_doll regulator rolled_strip_base sim_card_set switch tape terminalblock toothbrush "
           "toy toy_brick transistor1 u_block usb usb_adaptor vcpill wooden_beads woodstick zipper").split()
old = ["woodstick", "pcb", "tape", "porcelain_doll", "phone_battery"]
rest = sorted(set(realiad) - set(old))
random.Random(20261113).shuffle(rest)
out = {"_note": "Final-evaluation roles. T_var and R_test may be scored once, after the recipe tag.",
       "source": sorted(order[48:] + s["val"]), "calibration": sorted(s["test"]), "T_var": sorted(order[:48]),
       "R_test": sorted(rest[:15]), "R_dev": sorted(old + rest[15:])}
sets = [set(out[k]) for k in ("source", "calibration", "T_var")]
assert sum(map(len, sets)) == len(set.union(*sets)) == 160 and [len(x) for x in sets] == [92, 20, 48]
Path("splits/final_v2.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: len(v) for k, v in out.items() if k != "_note"}, out["T_var"][:5], out["R_test"][:3])
