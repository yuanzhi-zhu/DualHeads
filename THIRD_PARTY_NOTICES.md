# Third-party code and assets

## Code in this repository

| Path | Origin | License |
|---|---|---|
| `flow_grpo/` (reward scorers, `ema.py`, `stat_tracking.py`) | [Flow-GRPO](https://github.com/yifan123/flow_grpo), as trimmed and extended in [TDM-R1](https://github.com/Luo-Yihong/TDM-R1) | MIT (Flow-GRPO); see the TDM-R1 repository for its terms |
| `flow_grpo/hpsv3_scorer.py` | [HPSv3](https://github.com/MizzenAI/HPSv3), commit `bd0c5fc` | MIT, notice kept in the file |
| `flow_grpo/gen_eval.py` | [GenEval](https://github.com/djghosh13/geneval) evaluation logic, via Flow-GRPO | MIT |

## Models and data used, not redistributed

| Asset | Source |
|---|---|
| Stable Diffusion 3.5 Medium | `stabilityai/stable-diffusion-3.5-medium` (Stability AI Community License) |
| TDM four-step LoRA for SD3.5-M | `Luo-Yihong/TDM_sd3-5_lora` |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` |
| PaddleOCR | `paddleocr` package (Apache-2.0) |
| PickScore, CLIP ViT-H/14, CLIP ViT-L/14, HPSv2.1, HPSv3, ImageReward, Mask2Former (GenEval) | see `scripts/download_assets.sh` |
| Pick-a-Pic v1 | `pickapic-anonymous/pickapic_v1`, revision `8e69b58d` |

## Prompt files in `dataset/`

| Path | Source |
|---|---|
| `dataset/ocr/` | Flow-GRPO OCR prompts (`train5k.txt`: the first 5,000 training prompts) |
| `dataset/geneval/test_metadata.jsonl` | Flow-GRPO GenEval test prompts (GenEval task format) |
| `dataset/geneval/train10k_metadata.jsonl`, `train15k_count25_colorattr20_metadata.jsonl` | 10k of the Flow-GRPO GenEval training prompts, and its rebalancing (`tools/build_rebalanced_geneval.py`) |
| `dataset/pickscore/train.txt` | Flow-GRPO Pick-a-Pic training prompts |
| `dataset/drawbench/` | DrawBench (Imagen) prompts |
