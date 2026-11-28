"""Figure 6 (Wiki80 controlled noise, Macro-F1): points over seeds 42, 13 and 123.
Three-seed points: baselines at sym_0/sym_20/sym_40/asym_20/asym_40; DSRE-LLM and Qwen3-8B-FT at sym_0/sym_40/asym_40.
Each DSRE-LLM run uses the c_max selected on its own noisy validation set (results/w80_cmax_select_r4.log, run order s42, s13, s123).
Each seed uses its own noise injection (data_prep/make_w80_noise_seed.py). Output: $DSRE_RESULTS/fig6_r4.json"""
import json, re
import numpy as np
from common import DS, P, C, RUNS, RES, FN, FTLR, load_cache, pick

w = DS("wiki80", f"{P}/wiki80/test.jsonl", f"{C}/wiki80/entity_types.jsonl")
TV = load_cache(f"{C}/wiki80/test8b_votes.jsonl")
SEEDS = (42, 13, 123)
CM = {}
for ln in open(f"{RES}/w80_cmax_select_r4.log"):
    m = re.match(r"(\w+_\d+) selected ([0-9.]+)", ln)
    if m:
        CM.setdefault(m.group(1), []).append(float(m.group(2)))
assert all(len(v) == 3 for v in CM.values()), CM

def mf1(d, votes=None, c=0.0):
    p, u = w.probs(d); assert u == w.uids
    if votes is not None and c > 0:
        p = w.fuse(p, u, votes, c)
    return pick(w.ev(p), ("macro_f1",))["macro_f1"]

out = {}
def add(lab, st, xs, extra=None):
    out.setdefault(lab, {})[st] = dict(runs=dict(zip(map(str, SEEDS), xs)), mean=float(np.mean(xs)), std=float(np.std(xs, ddof=1)), **(extra or {}))
    print(lab, st, "%.2f±%.2f" % (np.mean(xs), np.std(xs, ddof=1)), np.round(xs, 2), flush=True)

for st in ("sym_0", "sym_20", "sym_40", "asym_20", "asym_40"):
    for m, lab in (("pcnn_att", "PCNN+ATT"), ("bert-focal", "BERT-Focal"), ("roberta-mil", "RoBERTa-MIL")):
        add(lab, st, [mf1(f"{RUNS}/w80_{st}_bl_{m}_s{s}") for s in SEEDS])
for st in ("sym_0", "sym_40", "asym_40"):
    add("Qwen3-8B-FT", st, [mf1(f"{RUNS}/w80_{st}_ft_lr{FTLR}_8b_s{s}_v4/eval_test") for s in SEEDS])
    add("DSRE-LLM (Ours)", st, [mf1(f"{RUNS}/w80_{st}_{FN}_8b_s{s}_v4/eval_test", TV, c) for s, c in zip(SEEDS, CM[st])], {"c_max": CM[st]})
json.dump(out, open(f"{RES}/fig6_r4.json", "w"), indent=1)
