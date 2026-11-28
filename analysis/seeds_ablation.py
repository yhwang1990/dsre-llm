"""Table 9 (ablation, full NYT10 test set): mean and standard deviation over seeds 42, 13 and 123.
Metrics are the 'fused' block of eval_test_full/result.json of each run (computed by infer.py, gold labels aligned by row).
Variants: runs/abl_<variant>_v4_4b_s<seed>; the three ontology-isolating rows reuse the full model of each seed
(s42: abl_full_v4_4b_s42; s13/s123: nyt10_cwf5l1_4b_s<seed>_v3). Output: $DSRE_RESULTS/ablation_r4.json"""
import json, os, statistics as st

R = os.environ.get("DSRE_ROOT", "workspace") + "/runs"
OUT = os.environ.get("DSRE_RESULTS", os.environ.get("DSRE_ROOT", "workspace") + "/results") + "/ablation_r4.json"
SEEDS = (42, 13, 123)
K = ("auc_pr", "p@100", "mean_p@n", "micro_f1_nonNA", "macro_f1")
VAR = "no_onto no_contrast inst_only proto_only no_cw no_anchor no_freq no_onto_contrast no_all".split()


def full_dir(s):
    return f"{R}/abl_full_v4_4b_s42" if s == 42 else f"{R}/nyt10_cwf5l1_4b_s{s}_v3"


def runs(j):
    if j in VAR:
        return [f"{R}/abl_{j}_v4_4b_s{s}/eval_test_full" for s in SEEDS]
    suf = {"full4b": "", "keepcot": "_keepcot", "coarse": "_onto_coarse", "noisy": "_onto_noisy"}[j]
    return [f"{full_dir(s)}/eval_test_full{suf}" for s in SEEDS]


out = {}
for j in VAR + ["full4b", "keepcot", "coarse", "noisy"]:
    vals, missing = [], []
    for d in runs(j):
        f = d + "/result.json"
        x = json.load(open(f)).get("fused") if os.path.exists(f) else None
        if x is None:
            missing.append(d); continue
        vals.append({k: 100 * x[k] for k in K})
    row = {"n": len(vals), "missing": missing, "per_seed": vals}
    if vals:
        row["mean"] = {k: st.mean(v[k] for v in vals) for k in K}
        row["std"] = {k: (st.stdev(v[k] for v in vals) if len(vals) > 1 else 0.0) for k in K}
    out[j] = row
json.dump(out, open(OUT, "w"), indent=1)
for j, r in out.items():
    if "mean" not in r:
        print(j, "MISSING", r["missing"]); continue
    cells = " & ".join(f"{r['mean'][k]:.2f}{{\\scriptsize$\\pm${r['std'][k]:.2f}}}" for k in K)
    print(f"{j:18s} n={r['n']} & {cells} \\\\")
