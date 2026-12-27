#!/bin/bash
# Table 1, SD3.5-M with the GenEval reward. Stages run in order; pass a subset to run only those:
#   bash scripts/sd35_geneval.sh [pool] [head] [train] [eval]
# pool: SD3.5-M teacher, 8 draws for each of 10,000 prompts, scored with the official GenEval
#       detector (1 GPU; split with --lo/--hi). head: warm-up on the first 5,000 prompts (1 GPU).
# train: two stages on 4 GPUs, as in the paper run: lambda_R = 25 on 10k prompts for 1,840 steps,
#        then lambda_R = 50 on the rebalanced 15k prompts up to step 4,920 (~20 h each on H100).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}; RUNS=${RUNS:-runs}; NGPU=${NGPU:-4}
POOL=$DATA/pools/geneval_teacher10k; HEAD=$DATA/heads/geneval_teacher5k.pt
RUN1=$RUNS/sd35_geneval_stage1; RUN2=$RUNS/sd35_geneval_stage2
TDM=$(huggingface-cli download --quiet Luo-Yihong/TDM_sd3-5_lora tdm_sd3-5_lora.ckpt)
STAGES=${*:-pool head train eval}

for stage in $STAGES; do case $stage in
pool)
  python -m tools.build_teacher_pool --prompts dataset/geneval/train10k_metadata.jsonl --reward_fn geneval \
      --scheduler euler --seed 1234 --per_image_seeds --seed_period 5000 --out $POOL ;;
head)
  python -m tools.pretrain_reward_head --pool $POOL --out $HEAD --reward_fn geneval --n_shards 5000 \
      --group 8 --groups_per_step 8 --steps 2000 --lr 1e-4 --reward_std_mode global --reward_adv_clip 2.5 \
      --reward_beta 1 --val_shards 200 --micro_batch 2 --seed 42 ;;
train)
  torchrun --standalone --nproc_per_node=$NGPU -m dualheads.train --config configs/sd35_geneval_stage1.json \
      --init "$TDM" --dataset dataset/geneval/train10k_metadata.jsonl --pool $POOL --init_heads $HEAD --out $RUN1
  torchrun --standalone --nproc_per_node=$NGPU -m dualheads.train --config configs/sd35_geneval_stage2.json \
      --init "$TDM" --dataset dataset/geneval/train15k_count25_colorattr20_metadata.jsonl --pool $POOL \
      --resume $RUN1/checkpoints/checkpoint-1840 --out $RUN2 ;;
eval)
  CKPT=$RUN2/checkpoints/checkpoint-4920
  for steps in 4 2; do
    python -m dualheads.evaluate --dataset dataset/geneval/test_metadata.jsonl --reward_fn '{"geneval": 1.0}' \
        --reward_batch_size 1 --ckpt $CKPT --ema --steps $steps --batch 8 --seed 0 \
        --save_json $RUN2/eval/geneval_${steps}step.json
    python -m tools.geneval_score $RUN2/eval/geneval_${steps}step.json
    python -m tools.eval_drawbench --ckpt $CKPT --ema --steps $steps --save_json $RUN2/eval/drawbench_${steps}step.json
  done ;;
*) echo "unknown stage: $stage" >&2; exit 1 ;;
esac; done
