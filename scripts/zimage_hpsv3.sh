#!/bin/bash
# Table 2, Z-Image-Turbo with the HPSv3 reward on Pick-a-Pic prompts; the reference pool is the
# original Pick-a-Pic images. Needs scripts/pickapic_data.sh first.
#   bash scripts/zimage_hpsv3.sh [pool] [head] [train] [eval]
# pool: VAE-encode + HPSv3-score both image sets, pair them (1 GPU per --start/--stop range).
# head: HPSv3 warm-up on the pairs, 1,000 updates (1 GPU, ~6 h). train: 4 GPUs (H100 80GB); the
# paper reports checkpoint 120 (~12 h). The student starts from Z-Image-Turbo itself (--init "").
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}; RUNS=${RUNS:-runs}; NGPU=${NGPU:-4}
ZIMAGE=$(huggingface-cli download --quiet Tongyi-MAI/Z-Image-Turbo)
P=$DATA/pickapic; POOL=$P/zimage_hpsv3_pool; HEAD=$DATA/heads/pickapic_zimage_hpsv3; RUN=$RUNS/zimage_hpsv3
Z=(--model_backend zimage --model $ZIMAGE)
STAGES=${*:-pool head train eval}

for stage in $STAGES; do case $stage in
pool)
  for side in primary counterpart; do
    out=$POOL; [ $side = counterpart ] && out=$P/zimage_hpsv3_counterpart_pool
    # Two ranges per side, as in the paper; they can run on separate GPUs.
    for range in "0 12716" "12716 25432"; do set -- $range
      python -m tools.build_pickapic_pool --dataset $P/$side --out $P/zimage_build/${side}_$1 "${Z[@]}" \
          --reward_fn '{"hpsv3": 1}' --batch 4 --reward_batch_size 4 --start $1 --stop $2
    done
    python -m tools.assemble_pickapic_pool --dataset $P/$side --parts $P/zimage_build/${side}_0 \
        $P/zimage_build/${side}_12716 --out $out
  done
  python -m tools.merge_pickapic_pairs --primary $POOL --counterpart $P/zimage_hpsv3_counterpart_pool \
      --out $P/zimage_hpsv3_pairs
  python -m tools.prepare_pickapic_head_split --pool $P/zimage_hpsv3_pairs --out $P/zimage_hpsv3_pairs_split --val-shards 512 ;;
head)
  python -m tools.pretrain_reward_head "${Z[@]}" --pool $P/zimage_hpsv3_pairs_split --out $HEAD/heads.pt \
      --reward_fn hpsv3 --group 2 --groups_per_step 48 --micro_batch 1 --steps 1000 --lr 1e-4 \
      --head_sig_lo 0.25 --head_sig_hi 0.98 --reward_std_mode global --reward_adv_clip 2.5 --reward_beta 1 \
      --n_shards 0 --val_shards 512 --eval_every 100 --save_every 100 --seed 42 ;;
train)
  torchrun --standalone --nproc_per_node=$NGPU -m dualheads.train --config configs/zimage_hpsv3.json \
      --model $ZIMAGE --init "" --dataset $P/primary/train_available.txt --pool $POOL \
      --init_heads $HEAD/heads.pt --out $RUN ;;
eval)
  CKPT=$RUN/checkpoints/checkpoint-120
  for steps in 4 2; do
    python -m dualheads.evaluate "${Z[@]}" --dataset dataset/geneval/test_metadata.jsonl \
        --reward_fn '{"geneval": 1.0}' --reward_batch_size 1 --ckpt $CKPT --ema --steps $steps --batch 8 --seed 0 \
        --save_json $RUN/eval/geneval_${steps}step.json
    python -m tools.geneval_score $RUN/eval/geneval_${steps}step.json
    python -m dualheads.evaluate "${Z[@]}" --dataset dataset/ocr/test.txt --reward_fn '{"ocr": 1.0}' \
        --ckpt $CKPT --ema --steps $steps --batch 8 --seed 0 --save_json $RUN/eval/ocr_${steps}step.json
    python -m tools.eval_drawbench "${Z[@]}" --ckpt $CKPT --ema --steps $steps --save_json $RUN/eval/drawbench_${steps}step.json
  done ;;
*) echo "unknown stage: $stage" >&2; exit 1 ;;
esac; done
