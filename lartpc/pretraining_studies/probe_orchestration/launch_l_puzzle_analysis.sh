#!/bin/bash
# "L puzzle" analysis campaign (PI request 2026-10-23): why do the L cells with the
# LOWER pretext loss probe WORSE (L1 > L6 > L2a > L5 > L2 on probe; L2 < L2a < L5 < L3 ~ L6 < L1 on loss)?
# Three measurements, all on A100 under the gpu QOS cap (pacer counts them as other_gpus):
#
#  1. pretext_val_loss.py   Sonata loss of each final checkpoint, eval mode, end-of-schedule
#                           model params, on the 5,000-event val list AND a fixed 5,000-event
#                           train subset, inputs label_version=asis for every cell (= common-input
#                           re-evaluation of the Isambard cells too). Output:
#                           sonata/p5e/<run>/pretext_loss_asis_seed0.json
#  2. feature_stats.py      feature geometry of the 3072k backbone on the probe val set:
#                           effective rank, class separability, shrinkage-LDA readout.
#                           Output: exp/probes/<run>/img003072000/feature_stats_seed0.json
#  3. expanded-label probes label_version=expanded protocol probes of L1/L2/L2a/L6/M4/S9 at 3072k
#                           (launch_probe_sweep.py --label-version expanded --images 3072000;
#                           outputs under exp/probes_expanded/, heads under probe_heads_expanded/).
#
#   ./launch_l_puzzle_analysis.sh pretext [MAXPAR]    # job array over cmds_pretext_loss.txt
#   ./launch_l_puzzle_analysis.sh features [MAXPAR]   # job array over cmds_feature_stats.txt
#   ./launch_l_puzzle_analysis.sh expanded            # the six expanded probes (idempotent: .submitted markers)
# MAXPAR (default 2) = concurrent array tasks, keep 4 (XS1) + probes + MAXPAR <= 12.
set -eu
cd "$(dirname "$0")"
BUDGET=${BUDGET:-"epoch=1 eval_epoch=1 optimizer.lr=0.001 scheduler.max_lr=[0.001]"}
MAXPAR=${2:-2}
mkdir -p logs
case "${1:?pretext|features|expanded}" in
  pretext)
    N=$(wc -l < cmds_pretext_loss.txt)
    sbatch --job-name=anal_pretext --array=0-$((N-1))%${MAXPAR} --time=01:30:00 analysis_gpu.sbatch --cmdfile "$PWD/cmds_pretext_loss.txt" ;;
  features)
    N=$(wc -l < cmds_feature_stats.txt)
    sbatch --job-name=anal_feat --array=0-$((N-1))%${MAXPAR} --time=01:00:00 analysis_gpu.sbatch --cmdfile "$PWD/cmds_feature_stats.txt" ;;
  expanded)
    python3 launch_probe_sweep.py --repo "$PWD/../../.." --budget-opts "$BUDGET" --label-version expanded --images 3072000 \
      --runs P5E.L1-mc_lm_416k_c4-s0 P5E.L2-mc_lm_416k_c4_mup-s0 P5E.L2a-mc_lm_416k_c4_mup_spattn-s0 \
             P5E.L6-mc_lm_416k_c4_mup_fixheads-s0 P5E.M4-mc_lm_416k_c4_mup-s0 P5E.S9-mc_lm_416k_c4_lr16-s0 ;;
  *) echo "usage: $0 pretext|features|expanded [MAXPAR]"; exit 1 ;;
esac
