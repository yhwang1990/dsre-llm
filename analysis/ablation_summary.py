"""Summary of the Qwen3-4B ablation (Table 9) and the long-tail tiers (Table 6).
Inputs: result.json of each variant on the full NYT10 test set, the paired tests written by paired_ablation.py
(results/ablation/<variant>_paired.json) and the NYT10m re-evaluation written by nyt10m_ablation.py (<variant>_nyt10m.json).
Difference = full model - variant; * marks p < 0.05. Output: results/ablation/summary.json"""
import json, os
from common import RUNS, RES

F = RUNS + "/abl_full_v4_4b_s42"; O = RES + "/ablation"
D = {"full": F + "/eval_test_full"}
for j in "no_onto no_contrast inst_only proto_only no_cw no_anchor no_freq no_onto_contrast no_all".split():
    D[j] = f"{RUNS}/abl_{j}_v4_4b_s42/eval_test_full"
# ontology-isolating variants share the trained full model and only change the LLM votes
D.update(keepcot=F + "/eval_test_full_keepcot", coarse=F + "/eval_test_full_onto_coarse", noisy=F + "/eval_test_full_onto_noisy")
K = ("auc_pr", "p@100", "micro_f1_nonNA", "macro_f1")
out = {}
for j, d in D.items():
    x = json.load(open(d + "/result.json"))["fused"]
    row = {"full": {k: 100 * x[k] for k in K}, "full_p": {}, "m": {}, "m_p": {}}
    p = f"{O}/{j}_paired.json"
    if j != "full" and os.path.exists(p):
        v = json.load(open(p))["variants"][j]["paired"]; row["full_p"] = {k: v[k]["p_two_sided"] for k in K}
    z = json.load(open(f"{O}/{'no_onto' if j == 'full' else j}_nyt10m.json"))
    if j == "full":
        row["m"] = {k: 100 * z["ref"]["fused"][k] for k in K}
    else:
        v = z["variants"][j]; row["m"] = {k: 100 * v["fused"][k] for k in K}; row["m_p"] = {k: v["paired"][k]["p_two_sided"] for k in K}
    out[j] = row
json.dump(out, open(f"{O}/summary.json", "w"), indent=1)


def cell(r, s, k):
    star = "*" if r[s + "_p"].get(k, 1) < 0.05 else ""
    return f"{r[s][k]:.2f}{star}"


print("variant | NYT10: AUC P@100 Mi Ma | NYT10m: AUC P@100 Mi Ma")
for j, r in out.items():
    print(j, "|", " ".join(cell(r, "full", k) for k in K), "|", " ".join(cell(r, "m", k) for k in K))
