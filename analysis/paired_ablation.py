"""Paired significance test of the ablation variants (Table 9) and gated-subset analysis.
(A) The full model and each variant are evaluated on the same bootstrap resamples of test bags (one resample applied to both);
    reports the mean difference, 95% CI and two-sided p. Sentence-level correctness is also compared with an exact McNemar test.
(B) For each variant, on the instances it sends to the LLM: agreement of argmax with gold before and after fusion, and the
    numbers of wrong-to-right and right-to-wrong flips.
Usage: python paired_ablation.py --test-file <test.jsonl> --rel2id <rel2id.json> --ref <ref eval dir> --var name=<eval dir> ... --out <json>"""
import argparse, json, os, sys
import numpy as np
from math import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dsre import data as D
from dsre import evaluate as E


def load(d):
    f = os.path.join(d, "probs_fused.npy")
    return np.load(f), np.load(os.path.join(d, "probs.npy"))


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--rel2id", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--c-max", type=float, default=0.25)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rel2id = json.load(open(a.rel2id)); K = len(rel2id); na = rel2id["NA"]
    insts = D.load_jsonl(a.test_file)
    gold = np.array([rel2id.get(x["relation"], na) for x in insts])
    bag_ids = [D.bag_key(x) for x in insts]
    keys, bags, _ = E.bag_aggregate(np.zeros((len(insts), 1)), bag_ids)
    members = [np.array(bags[k]) for k in keys]
    bag_gold = [set(int(gold[i]) for i in m) for m in members]
    nb = len(keys)

    def bag_probs(p):
        return np.stack([p[m].max(axis=0) for m in members])

    def metrics(bp, yp, pick):
        sc, lab = E._facts(bp[pick], [bag_gold[i] for i in pick], K, na)
        auc = E.pr_curve_auc(sc, lab)[0]
        pn = E.precision_at_n(sc, lab)
        sel = np.concatenate([members[i] for i in pick])
        s = E.sentence_level_summary(gold[sel], yp[sel], K, na_id=na)
        return {"auc_pr": auc, "p@100": pn[100], "mean_p@n": float(np.mean([pn[100], pn[200], pn[300]])),
                "micro_f1_nonNA": s["micro_f1_nonNA"], "macro_f1": E.macro_f1(gold[sel], yp[sel], K, na_id=na),
                "macro_f1_support20": s["macro_f1_support20"]}

    ref_f, ref_c = load(a.ref)
    ref_bp, ref_y = bag_probs(ref_f), ref_f.argmax(1)
    full_pick = np.arange(nb)
    ref_m = metrics(ref_bp, ref_y, full_pick)
    out = {"ref": a.ref, "ref_metrics": ref_m, "n_boot": a.n_boot, "variants": {}}
    for spec in a.var:
        name, d = spec.split("=", 1)
        vf, vc = load(d)
        vbp, vy = bag_probs(vf), vf.argmax(1)
        vm = metrics(vbp, vy, full_pick)
        rng = np.random.RandomState(0)
        diffs = {k: [] for k in ref_m}
        for _ in range(a.n_boot):
            pick = rng.randint(0, nb, nb)
            r = metrics(ref_bp, ref_y, pick); v = metrics(vbp, vy, pick)
            for k in diffs:
                diffs[k].append(r[k] - v[k])
        paired = {}
        for k, ds in diffs.items():
            ds = np.array(ds); obs = ref_m[k] - vm[k]
            p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
            paired[k] = {"full_minus_var": obs, "boot_mean": float(ds.mean()), "boot_std": float(ds.std()),
                         "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "p_two_sided": float(min(1.0, p))}
        # McNemar on sentence-level argmax correctness (all instances / gold non-NA instances only)
        rc, vc_ = ref_y == gold, vy == gold
        mc = {}
        for tag, mask in (("all", np.ones(len(gold), bool)), ("gold_nonNA", gold != na)):
            b = int((rc & ~vc_ & mask).sum()); c = int((~rc & vc_ & mask).sum())
            mc[tag] = {"full_right_var_wrong": b, "full_wrong_var_right": c, "p": mcnemar_p(b, c)}
        # gated subset: the instances this variant itself sends to the LLM
        need = E.needs_llm(vc, a.c_max)
        y0, y1 = vc.argmax(1)[need], vy[need]; g = gold[need]
        gate = {"n_called": int(need.sum()), "acc_before": float((y0 == g).mean()), "acc_after": float((y1 == g).mean()),
                "wrong_to_right": int(((y0 != g) & (y1 == g)).sum()), "right_to_wrong": int(((y0 == g) & (y1 != g)).sum()),
                "changed": int((y0 != y1).sum())}
        gn = g != na
        gate["acc_before_goldnonNA"] = float((y0[gn] == g[gn]).mean()) if gn.any() else None
        gate["acc_after_goldnonNA"] = float((y1[gn] == g[gn]).mean()) if gn.any() else None
        out["variants"][name] = {"dir": d, "metrics": vm, "paired": paired, "mcnemar": mc, "gated_subset": gate}
        print(name, json.dumps({k: [round(100 * v["full_minus_var"], 2), round(v["p_two_sided"], 3)] for k, v in paired.items()}),
              "mcnemar", mc["all"]["p"], "gate", gate, flush=True)
    # gated subset of the full model
    need = E.needs_llm(ref_c, a.c_max); y0, y1, g = ref_c.argmax(1)[need], ref_y[need], gold[need]
    out["ref_gated_subset"] = {"n_called": int(need.sum()), "acc_before": float((y0 == g).mean()), "acc_after": float((y1 == g).mean()),
                               "wrong_to_right": int(((y0 != g) & (y1 == g)).sum()), "right_to_wrong": int(((y0 == g) & (y1 != g)).sum()),
                               "changed": int((y0 != y1).sum())}
    print("ref gate", out["ref_gated_subset"])
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
