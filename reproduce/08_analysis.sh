#!/bin/bash
# Step 8: rebuild the tables and figures from the saved probabilities (CPU only). Results go to $DSRE_ROOT/results.
source "$(dirname "$0")/lib.sh"
cd $CODE/analysis
python3 table2.py                       # Tables 2-3
python3 table2_nyt10m.py                # NYT10m columns of Table 2
python3 tables_cpu.py                   # Table 7, Table 8, data of Figure 6
python3 cmax_sensitivity.py 0.1,0.2,0.25,0.3,0.4   # Table 10
python3 noise_types.py                  # Table 5
python3 error_analysis.py               # Section 4.2.1
# Tables 6 and 9: paired bootstrap against the full model, on NYT10 and on NYT10m
F=$RUNS/abl_full_v4_4b_s42; mkdir -p $R/results/ablation
for j in no_onto no_contrast inst_only proto_only no_cw no_all no_onto_contrast no_anchor no_freq keepcot coarse noisy; do
  case $j in keepcot) d=$F/eval_test_full_keepcot ;; coarse|noisy) d=$F/eval_test_full_onto_$j ;; *) d=$RUNS/abl_${j}_v4_4b_s42/eval_test_full ;; esac
  python3 paired_ablation.py --test-file $NYT/test_full.jsonl --rel2id $NYT/rel2id.json --ref $F/eval_test_full --var $j=$d \
    --c-max 0.3 --n-boot 500 --out $R/results/ablation/${j}_paired.json
  python3 nyt10m_ablation.py --test-full $NYT/test_full.jsonl --rel2id $NYT/rel2id.json --nyt10m-test $R/data_ext/nyt10m/nyt10m_test.txt \
    --nyt10m-rel2id $R/data_ext/nyt10m/nyt10m_rel2id.json --ref full=$F/eval_test_full --var $j=$d --tiers $TIERS --c-max 0.3 --n-boot 500 \
    --out $R/results/ablation/${j}_nyt10m.json
done
python3 ablation_summary.py
python3 fig_data.py --ds nyt10; python3 fig_data.py --ds gids; python3 plot_figs.py; python3 plot_fig6.py   # Figures 5-7
