#!/bin/bash
# Download the models and reward checkpoints. Generators go to the Hugging Face cache; reward
# checkpoints go to reward_ckpts/, where flow_grpo/ looks for them. Run once with network access.
#   bash scripts/download_assets.sh [sd35] [zimage] [ocr] [geneval] [pickapic] [drawbench]   (default: all)
# SD3.5-Medium is gated: accept its license on huggingface.co and `huggingface-cli login` first.
set -euo pipefail
cd "$(dirname "$0")/.."
R=reward_ckpts; mkdir -p $R
want() { [ $# -eq 0 ] || [[ " ${ARGS[*]} " == *" $1 "* ]]; }
ARGS=("$@")
dl() { huggingface-cli download "$@"; }

if want sd35; then
  dl stabilityai/stable-diffusion-3.5-medium
  dl Luo-Yihong/TDM_sd3-5_lora tdm_sd3-5_lora.ckpt
fi
if want zimage; then
  dl Tongyi-MAI/Z-Image-Turbo
fi
if want ocr; then
  # PaddleOCR fetches its English models into ~/.paddleocr on first use; trigger it here.
  python -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)"
fi
if want geneval; then
  # Mask2Former detector of the official GenEval protocol (needs mmdet 2.x, see README) + CLIP ViT-L/14.
  wget -nc -P $R https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth
  python -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')"
fi
if want pickapic || want drawbench; then
  dl yuvalkirstain/PickScore_v1 --local-dir $R/PickScore_v1
  dl laion/CLIP-ViT-H-14-laion2B-s32B-b79K --local-dir $R/CLIP-ViT-H-14-laion2B-s32B-b79K
  dl openai/clip-vit-large-patch14 --local-dir $R/clip-vit-large-patch14
  dl xswu/HPSv2 HPS_v2.1_compressed.pt --local-dir $R/HPSv2
fi
if want zimage || want drawbench; then
  python -m tools.prepare_hpsv3_assets
fi
if want drawbench; then
  python -c "import ImageReward as RM; RM.load('ImageReward-v1.0', device='cpu')"
fi
echo "assets ready"
