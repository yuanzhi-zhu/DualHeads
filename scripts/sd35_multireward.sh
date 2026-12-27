#!/bin/bash
# SD3.5-M with the sum of PickScore, CLIPScore and HPSv2.1 on Pick-a-Pic prompts; the reference pool
# is the original Pick-a-Pic images. Needs scripts/pickapic_data.sh first.
#   bash scripts/sd35_multireward.sh [pool] [head] [train] [eval]
# pool: VAE-encode + HPSv2.1-score both image sets, pair them (1 GPU). head: HPSv2.1 warm-up on the
# pairs, 1,000 updates (1 GPU). train: 4 GPUs (H100 80GB), ~20 h for 1,840 steps.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}; RUNS=${RUNS:-runs}; NGPU=${NGPU:-4}
SD35=stabilityai/stable-diffusion-3.5-medium
P=$DATA/pickapic; POOL=$P/sd35_hpsv2_pool; HEAD=$DATA/heads/pickapic_sd35_hpsv2; RUN=$RUNS/sd35_multireward
TDM=$(huggingface-cli download --quiet Luo-Yihong/TDM_sd3-5_lora tdm_sd3-5_lora.ckpt)
STAGES=${*:-pool head train eval}

for stage in $STAGES; do case $stage in
pool)
  for side in primary counterpart; do
    out=$POOL; [ $side = counterpart ] && out=$P/sd35_hpsv2_counterpart_pool
    python -m tools.build_pickapic_pool --dataset $P/$side --out $out --model $SD35 \
        --reward_fn '{"hpsv2": 1}' --batch 4 --reward_batch_size 4
  done
  python -m tools.merge_pickapic_pairs --primary $POOL --counterpart $P/sd35_hpsv2_counterpart_pool \
      --out $P/sd35_hpsv2_pairs
  python -m tools.prepare_pickapic_head_split --pool $P/sd35_hpsv2_pairs --out $P/sd35_hpsv2_pairs_split --val-shards 512 ;;
head)
  python -m tools.pretrain_reward_head --model $SD35 --pool $P/sd35_hpsv2_pairs_split --out $HEAD/heads.pt \
      --reward_fn hpsv2 --group 2 --groups_per_step 48 --micro_batch 8 --steps 1000 --lr 1e-4 \
      --head_sig_lo 0.25 --head_sig_hi 0.98 --reward_std_mode global --reward_adv_clip 2.5 --reward_beta 1 \
      --n_shards 0 --val_shards 512 --eval_every 100 --save_every 100 --seed 42 ;;
train)
  torchrun --standalone --nproc_per_node=$NGPU -m dualheads.train --config configs/sd35_multireward.json \
      --init "$TDM" --dataset $P/primary/train_available.txt --pool $POOL --init_heads $HEAD/heads.pt --out $RUN ;;
eval)
  python -m tools.eval_drawbench --ckpt $RUN/checkpoints/checkpoint-1840 --ema --save_json $RUN/eval/drawbench_4step.json ;;
*) echo "unknown stage: $stage" >&2; exit 1 ;;
esac; done
