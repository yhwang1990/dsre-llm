"""Wiki80 noise for additional seeds: the same injection as prepare_data.py (same inject_noise, transition matrix and relation set),
with the injection seed set to the training seed; writes train_main_<mode>_<rate>_s<seed>.jsonl.
Usage: python make_w80_noise_seed.py <DSRE_ROOT> <seed> [--check]   (--check reproduces the seed-42 files and compares them)"""
import json, os, sys, hashlib
R = sys.argv[1]; seed = int(sys.argv[2]); check = "--check" in sys.argv
sys.path.insert(0, os.path.join(R, "code"))
from dsre import data as D
W = os.path.join(R, "data_prepared", "wiki80")
rels = sorted(json.load(open(os.path.join(W, "rel2id.json"))))
T = json.load(open(os.path.join(R, "data", "wiki80_asym_T.json")))["transition"]
wmain = D.load_jsonl(os.path.join(W, "train_main.jsonl"))
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
for rate in (0.2, 0.4):
    for mode in ("symmetric", "asymmetric"):
        noisy = D.inject_noise(wmain, rate, mode, seed=seed, transition=T, relations=rels)
        name = "train_main_%s_%d" % (mode, int(rate * 100))
        out = os.path.join(W, name + ("_chk.jsonl" if check else "_s%d.jsonl" % seed))
        D.save_jsonl(noisy, out)
        rate_real = sum(x["is_noisy"] for x in noisy) / len(noisy)
        if check:
            same = md5(out) == md5(os.path.join(W, name + ".jsonl")); os.remove(out)
            print(name, "seed", seed, "noise %.4f" % rate_real, "IDENTICAL" if same else "DIFFERENT")
        else:
            print(name, "seed", seed, "noise %.4f" % rate_real, "->", out)
