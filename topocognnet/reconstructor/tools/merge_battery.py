"""Merge per-shard eval_battery metrics.json files into an overall table and per-tier tables.
  python topocognnet/reconstructor/tools/merge_battery.py <root with shard*> [--out FILE.md]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("--out", type=Path, default=None)
a = ap.parse_args()
acc = {}
for f in sorted(glob.glob(str(a.root / "shard*" / "metrics.json"))):
    for name, B in json.load(open(f)).items():
        A = acc.setdefault(name, {"quality": [], "cldice": [], "apls": [], "dice": [], "tier": [], "j": {}})
        for k in ("quality", "cldice", "apls", "dice", "tier"): A[k] += B[k]
        for t, (tp, fp, fn) in B["j"].items():
            j = A["j"].setdefault(t, [0, 0, 0]); j[0] += tp; j[1] += fp; j[2] += fn
def summarize(B, sel):
    idx = [i for i, t in enumerate(B["tier"]) if sel(t)]; out = {}
    for k in ("quality", "cldice", "apls", "dice"):
        v = [B[k][i] for i in idx if np.isfinite(B[k][i])]; out[k] = float(np.mean(v)) if v else float("nan")
    jt = sum(B["j"][t][0] for t in B["j"] if sel(t)); jf = sum(B["j"][t][1] for t in B["j"] if sel(t)); jn = sum(B["j"][t][2] for t in B["j"] if sel(t))
    jp, jr = jt / max(jt + jf, 1), jt / max(jt + jn, 1)
    out["junc_f1"] = 2 * jp * jr / max(jp + jr, 1e-9) if (jt + jf + jn) else float("nan"); out["n"] = len(idx); return out
def table(title, sel):
    s = f"### {title}\n| model | Quality@3cm | clDice | APLS | junc F1 | Dice (ref.) | n |\n|---|---|---|---|---|---|---|\n"
    for name, B in acc.items():
        r = summarize(B, sel)
        if r["n"] == 0: continue
        f = lambda k: f"{r[k]:.3f}" if np.isfinite(r[k]) else "-"
        s += f"| {name} | {f('quality')} | {f('cldice')} | {f('apls')} | {f('junc_f1')} | {f('dice')} | {r['n']} |\n"
    return s
tiers = sorted({t for B in acc.values() for t in B["tier"]}, key=lambda t: {"light": 0, "medium": 1, "heavy": 2, "xheavy": 3}.get(t, 9))
md = table("ALL", lambda t: True) + "".join("\n" + table(tr, lambda t, _tr=tr: t == _tr) for tr in tiers)
print(md)
if a.out: a.out.write_text(md)
