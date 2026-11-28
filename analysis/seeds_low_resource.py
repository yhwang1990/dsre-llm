"""Table 8 (low resource, NYT10 20% test subset): mean and standard deviation over seeds 13, 42 and 123.
Same evaluation as tables_cpu.py (gold labels aligned by row; DSRE-LLM fused at c_max 0.25 with Qwen3-8B votes).
Usage: DSRE_ROOT=... python seeds_low_resource.py   (run inside analysis/). Output: $DSRE_RESULTS/lowres_r4.json"""
import json
import numpy as np
from common import DS, P, C, RUNS, RES, FN, CMAX, FTLR, BEST, load_cache, subset_rows, pick

nyt = DS("nyt10", f"{P}/nyt10/test_full.jsonl", f"{C}/nyt10/entity_types.jsonl")
sub = DS("nyt10", f"{P}/nyt10/test_sub20.jsonl", f"{C}/nyt10/entity_types.jsonl")
rows = subset_rows(nyt, sub)
V8 = {}
for f in (f"{C}/nyt10/test_full_votes.jsonl", f"{C}/nyt10/test_sub20_votes.jsonl"):
    V8.update({k: x for k, x in load_cache(f).items() if k not in V8})

def full_on_sub(d, votes=None):
    p, u = nyt.probs(d); assert u == nyt.uids
    if votes is not None:
        p = nyt.fuse(p, u, votes, CMAX["nyt10"])
    return pick(nyt.ev(p[rows], rows))

def on_sub(d, votes=None):
    p, u = sub.probs(d); assert u == sub.uids
    if votes is not None:
        p = sub.fuse(p, u, votes, CMAX["nyt10"])
    return pick(sub.ev(p))

def cell(name, frac, s):
    for nm, lr, m in (("PCNN+ATT", "pcnn_att", "pcnn"), ("BERT-Focal", "bert-focal", "focal"), ("RoBERTa-MIL", "roberta-mil", "mil")):
        if name == nm:
            return full_on_sub(f"{RUNS}/tune/nyt10_{m}_{BEST[('nyt10', m)]}_s{s}" if frac == "10pct" else f"{RUNS}/lowres_{frac}_bl_{lr}_s{s}")
    tag, v = (f"ft_lr{FTLR}", None) if name == "Qwen3-8B-FT" else (FN, V8)
    if frac == "10pct":
        return full_on_sub(f"{RUNS}/nyt10_{tag}_8b_s{s}_v3/eval_test_full", v)
    return on_sub(f"{RUNS}/lowres_{frac}_{tag}_8b_s{s}_v4/eval_test_sub20", v)

out = {}
for name in ("PCNN+ATT", "BERT-Focal", "RoBERTa-MIL", "Qwen3-8B-FT", "DSRE-LLM (Ours)"):
    for frac in ("1pct", "5pct", "10pct"):
        runs = {s: cell(name, frac, s) for s in (13, 42, 123)}
        A = np.array([[r["macro_f1"], r["auc_pr"]] for r in runs.values()])
        out.setdefault(name, {})[frac] = {"runs": runs, "mean": A.mean(0).tolist(), "std": A.std(0, ddof=1).tolist()}
        print(name, frac, "MaF1 %.2f±%.2f" % (A[:, 0].mean(), A[:, 0].std(ddof=1)), "seeds(13,42,123)", np.round(A[:, 0], 2), flush=True)
json.dump(out, open(f"{RES}/lowres_r4.json", "w"), indent=1)
