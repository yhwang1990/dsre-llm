#!/bin/bash
# Step 7: Tables 6 and 9, ablation with the Qwen3-4B backbone (seed 42), full NYT10 test set; c_max 0.3 and Qwen3-4B votes.
# Variants without the ontology use votes generated without ontology guidance and no ontology gate.
# The three ontology-isolating variants reuse the trained full model and only change the LLM votes.
source "$(dirname "$0")/lib.sh"
O=$R/data/ontology; F=$RUNS/abl_full_v4_4b_s42
V4() {  # V4 <run> <votes suffix> <tag> [infer args]
  local run=$1 suf=$2 tag=$3; shift 3
  infer_votes $run $NYT/test_full.jsonl $NYT/rel2id.json $C/nyt10 $M4 $C/nyt10/test_full_4b_votes${suf}.jsonl test_full_4b $URL4 Qwen3-4B \
    --c-max 0.3 --bootstrap 0 --tag $tag "$@"
}
for j in full no_onto no_contrast inst_only proto_only no_cw no_onto_contrast no_all no_anchor no_freq; do
  train_cfg abl_${j}_v4_4b_s42
  if [[ $j == no_onto* || $j == no_all ]]; then PRE_EXTRA="--no-onto" V4 $RUNS/abl_${j}_v4_4b_s42 _noonto test_full --no-gate
  else V4 $RUNS/abl_${j}_v4_4b_s42 "" test_full; fi
done
# the full model on the 20% subset is also the seed-42 Qwen3-4B row of Table 7
infer_votes $F $NYT/test_sub20.jsonl $NYT/rel2id.json $C/nyt10 $M4 $C/nyt10/test_sub20_4b_votes.jsonl test_sub20_4b $URL4 Qwen3-4B
seed() { mkdir -p $F/eval_$1; for f in probs.npy uids.json encode_cost.json; do cp -n $F/eval_test_full/$f $F/eval_$1/; done; }
seed test_full_keepcot;     PRE_EXTRA="--no-onto" V4 $F _noonto test_full_keepcot --no-gate --reuse-probs
for v in coarse noisy; do
  seed test_full_onto_$v
  PRE_EXTRA="--ontology-variant $O/onto_$v.json" infer_votes $F $NYT/test_full.jsonl $NYT/rel2id.json $C/nyt10 $M4 $C/nyt10/test_full_4b_votes_onto_$v.jsonl \
    test_full_4b $URL4 Qwen3-4B --c-max 0.3 --bootstrap 0 --tag test_full_onto_$v --reuse-probs
done
