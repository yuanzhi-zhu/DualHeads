#!/bin/bash
# Table 1, SD3.5-M with the OCR reward. Stages run in order; pass a subset to run only those:
#   bash scripts/sd35_ocr.sh [pool] [head] [train] [eval]
# pool: SD3.5-M teacher, 8 draws for 5,000 prompts + 24 more where none is perfect (1 GPU; split
#       with --lo/--hi over several GPUs). head: reward-head warm-up, 2,000 updates (1 GPU, ~1 h).
# train: 4 GPUs (H100 80GB), ~22 h for 1,500 generator steps. eval: OCR test set and DrawBench.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}; RUNS=${RUNS:-runs}; NGPU=${NGPU:-4}
POOL=$DATA/pools/ocr_teacher5k; HEAD=$DATA/heads/ocr_teacher5k.pt; RUN=$RUNS/sd35_ocr
TDM=$(huggingface-cli download --quiet Luo-Yihong/TDM_sd3-5_lora tdm_sd3-5_lora.ckpt)
STAGES=${*:-pool head train eval}

for stage in $STAGES; do case $stage in
pool)
  python -m tools.build_teacher_pool --prompts dataset/ocr/train5k.txt --reward_fn ocr \
      --scheduler dpm --seed 8000 --seed_period 1250 --out $POOL
  python -m tools.build_teacher_pool --prompts dataset/ocr/train5k.txt --reward_fn ocr \
      --scheduler euler --seed 910000 --topup_below 0.999 --extra 24 --out $POOL ;;
head)
  python -m tools.pretrain_reward_head --pool $POOL --out $HEAD --reward_fn ocr --group 8 \
      --groups_per_step 8 --steps 2000 --reward_std_mode global --reward_adv_clip 2.5 \
      --n_shards 0 --val_shards 200 --eval_every 100 --save_every 500 --seed 0 ;;
train)
  torchrun --standalone --nproc_per_node=$NGPU -m dualheads.train --config configs/sd35_ocr.json \
      --init "$TDM" --dataset dataset/ocr/train5k.txt --pool $POOL --init_heads $HEAD --out $RUN ;;
eval)
  # Table 1 reports checkpoint 1000 (its 4-step DrawBench row used checkpoint 1500).
  CKPT=$RUN/checkpoints/checkpoint-1000
  for steps in 4 2; do
    python -m dualheads.evaluate --dataset dataset/ocr/test.txt --reward_fn '{"ocr": 1.0}' \
        --ckpt $CKPT --ema --steps $steps --batch 8 --seed 0 --save_json $RUN/eval/ocr_${steps}step.json
    python -m tools.eval_drawbench --ckpt $CKPT --ema --steps $steps --save_json $RUN/eval/drawbench_${steps}step.json
  done ;;
*) echo "unknown stage: $stage" >&2; exit 1 ;;
esac; done
