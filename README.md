# DualHeads: Reward-Tilted Few-Step Diffusion Made Simple

[Paper (arXiv:2610.28858)](https://arxiv.org/abs/2610.28858)

DualHeads adapts a few-step (distilled) diffusion generator to a reward using only reward evaluations
and reference samples. Two binary classifiers do the work, implemented as lightweight heads on the
frozen diffusion backbone:

- the **reward head** learns which samples of the same prompt score higher;
- the **reference head** (a discriminator) separates reference images from generated ones;

and the generator maximizes a weighted sum of their logits. With optimal heads this is
KL-regularized maximization of the learned reward, and the ratio of head weights sets the
regularization strength. The reward never needs to be differentiable: the code trains with OCR
accuracy, GenEval, PickScore/CLIPScore/HPSv2.1 and HPSv3, on SD3.5-Medium (from the 4-step TDM
student) and on Z-Image-Turbo.

## Setup

```bash
conda create -n dualheads python=3.10 -y && conda activate dualheads
pip install -r requirements.txt
pip install -e .
bash scripts/download_assets.sh            # or a subset: sd35 zimage ocr geneval pickapic drawbench
```

SD3.5-Medium is gated: accept its license on Hugging Face and run `huggingface-cli login` first.
Reward checkpoints are placed in `reward_ckpts/`, where the scorers in `flow_grpo/` look for them.
The GenEval reward and evaluation use the official GenEval detector, which needs the mmdet 2.x stack:

```bash
pip install -U openmim && mim install mmcv-full==1.7.2 && pip install mmdet==2.28.2
```

Tested with Python 3.10, PyTorch 2.6 (CUDA 12.6) and diffusers 0.37 on H100 80GB GPUs.

## Layout

| Path | Contents |
|---|---|
| `dualheads/train.py` | the trainer (one process per GPU under `torchrun`; SD3.5 and Z-Image) |
| `dualheads/heads_sd3.py`, `heads_zimage.py` | reward and reference heads on the frozen backbone |
| `dualheads/backends.py` | model loading, LoRA initialization, sampling and conditioning per backbone |
| `dualheads/evaluate.py` | reward evaluation on a test prompt file (OCR, GenEval, ...) |
| `dualheads/rewards.py`, `flow_grpo/` | reward scorers (weighted sums of OCR, GenEval, PickScore, CLIPScore, HPSv2.1, HPSv3, ...) |
| `tools/` | reference pools, reward-head warm-up, DrawBench and GenEval evaluation, Pick-a-Pic data |
| `configs/` | one JSON per paper experiment; `paper_runs.json` records the arguments of the runs behind the paper numbers |
| `scripts/` | end-to-end reproduction scripts |
| `dataset/` | prompt files |

## Checkpoints

The trained student LoRAs are on Hugging Face at [Yuanzhi/DualHeads](https://huggingface.co/Yuanzhi/DualHeads):

| Folder | Base model | Reward | References | Step |
|---|---|---|---|---|
| `sd35m-ocr` | SD3.5-Medium | OCR | SD3.5-M teacher samples | 1000 |
| `sd35m-geneval` | SD3.5-Medium | GenEval | SD3.5-M teacher samples | 4920 |
| `sd35m-ocr-nanobanana` | SD3.5-Medium | OCR | NanoBanana images | 1000 |
| `sd35m-geneval-nanobanana` | SD3.5-Medium | GenEval | NanoBanana images | 3800 |
| `zimage-turbo-hpsv3` | Z-Image-Turbo | HPSv3 | Pick-a-Pic images | 120 |

All are EMA weights, the ones evaluated in the paper. Each folder is a PEFT adapter that `--ckpt` loads directly (sampling: 4 LCM steps, no CFG, 512px):

```bash
huggingface-cli download Yuanzhi/DualHeads --local-dir checkpoints/DualHeads
python -m dualheads.evaluate --dataset dataset/ocr/test.txt --reward_fn '{"ocr": 1.0}' \
    --ckpt checkpoints/DualHeads/sd35m-ocr --image_dir samples/ocr
python -m tools.eval_drawbench --model_backend zimage --model <local Z-Image-Turbo snapshot> \
    --ckpt checkpoints/DualHeads/zimage-turbo-hpsv3 --save_json db.json
```

## How training works

Each cycle samples prompts, draws a group of 24 four-step rollouts per prompt and scores them. Within
each prompt the rewards are turned into soft targets in [0, 1] (centered by the prompt mean, divided
by the cycle's std, clipped at `--reward_adv_clip`), and the reward head is fit to them with BCE. The
reference head is fit to separate the prompt's best reference sample from the student's one-step
reconstruction. Then the generator (a LoRA on the backbone) is updated through both heads' logits,
weighted by `--reward_weight` and `--gan_weight`. Both heads read the noised latent through the frozen
backbone (LoRA disabled), so they add only small conv stacks on top of it.

Three inputs come before training:

1. **Prompts**: `dataset/` (OCR, GenEval) or Pick-a-Pic (`scripts/pickapic_data.sh`).
2. **Reference pool**: one or more scored latents per prompt (`shard_*.pt` or `packed_*.pt`). For OCR and
   GenEval these are best-of-8 samples of the SD3.5-M teacher (`tools/build_teacher_pool.py`); for
   Pick-a-Pic they are the original dataset images (`tools/build_pickapic_pool.py`).
3. **Reward-head warm-up**: `tools/pretrain_reward_head.py` fits the reward head on the scored pool, so
   training starts from an informative head (`--init_heads`).

The paper's NanoBanana-reference experiments replace the teacher samples with Gemini-generated
references. Those images and their SD3.5 latents are on Hugging Face at
[Yuanzhi/DualHeads](https://huggingface.co/datasets/Yuanzhi/DualHeads); a latent folder
(`OCR/sd35_vae/` or `Geneval/sd35_vae/`) can be passed to `--pool` as is.

Defaults of `dualheads.train` are the paper's recipe; `--config configs/<experiment>.json` sets the
rest. A minimal run on one GPU:

```bash
python -m dualheads.train --config configs/sd35_ocr_1gpu.json \
    --init $(huggingface-cli download --quiet Luo-Yihong/TDM_sd3-5_lora tdm_sd3-5_lora.ckpt) \
    --dataset dataset/ocr/train5k.txt --pool data/pools/ocr_teacher5k \
    --init_heads data/heads/ocr_teacher5k.pt --out runs/ocr_1gpu
```

Checkpoints are written to `<out>/checkpoints/checkpoint-N/` with the raw LoRA (`lora/`), its EMA
(`lora_ema/`, which the paper evaluates), both heads (`heads.pt`) and the full trainer state; `--resume`
continues from one.

## Reproducing the paper

Each script runs the whole chain (`pool`, `head`, `train`, `eval`) or the stages you name, e.g.
`bash scripts/sd35_ocr.sh train eval`. Data goes to `data/` and runs to `runs/` (override with `DATA=`
and `RUNS=`); training uses 4 GPUs (`NGPU=`). Runs on a different number of GPUs keep the same
optimization (group 24, 48 prompts and 4 generator updates per cycle) but draw different noise.

| Experiment | Script | Config | Paper checkpoint |
|---|---|---|---|
| SD3.5-M, OCR (Table 1) | `scripts/sd35_ocr.sh` | `sd35_ocr.json` | 1000 |
| SD3.5-M, GenEval (Table 1) | `scripts/sd35_geneval.sh` | `sd35_geneval_stage1.json`, `sd35_geneval_stage2.json` | 4920 |
| SD3.5-M, PickScore + CLIPScore + HPSv2.1 | `scripts/pickapic_data.sh`, `scripts/sd35_multireward.sh` | `sd35_multireward.json` | 1840 |
| Z-Image-Turbo, HPSv3 (Table 2) | `scripts/pickapic_data.sh`, `scripts/zimage_hpsv3.sh` | `zimage_hpsv3.json` | 120 |

Notes on the recipes, as run for the paper:

- **OCR pool**: 8 teacher draws per prompt (20 steps, CFG 4.5, DPM-Solver++), plus 24 Euler draws for
  the prompts without a perfect draw; prompts whose best reference scores below 0.6 get no
  reference-head loss.
- **GenEval** trains in two stages: lambda_R = 25 on `train10k` for 1,840 steps, then lambda_R = 50 on
  a rebalanced 15k prompt file (`tools/build_rebalanced_geneval.py`, more counting and color prompts)
  up to step 4,920. The second stage resumes the first; `--resume` allows the reward weight to change.
- **Z-Image** starts from Z-Image-Turbo itself (zero-delta LoRA, `--init ""`) and generates one image
  per training forward (`--micro_batch 1`).

Expected numbers (EMA weights, 512px, seed 0):

| | 4 steps | 2 steps |
|---|---|---|
| SD3.5-M OCR, OCR accuracy on `dataset/ocr/test.txt` | 0.923 | 0.910 |
| SD3.5-M GenEval, overall (`tools.geneval_score`) | 0.901 | 0.894 |

### Evaluation

```bash
# OCR or GenEval on a test file (batch i is seeded seed + i, so subsets reproduce the full run)
python -m dualheads.evaluate --dataset dataset/geneval/test_metadata.jsonl --reward_fn '{"geneval": 1.0}' \
    --reward_batch_size 1 --ckpt runs/<run>/checkpoints/checkpoint-N --ema --steps 4 --save_json ge.json
python -m tools.geneval_score ge.json
# DrawBench: HPSv3, Aesthetic, ImageReward, PickScore, CLIPScore, HPSv2.1 on the 200 unique prompts
python -m tools.eval_drawbench --ckpt runs/<run>/checkpoints/checkpoint-N --ema --save_json db.json
python -m tools.eval_drawbench --compare db.json baseline.json     # paired bootstrap interval
```

Z-Image takes `--model_backend zimage --model <local Z-Image-Turbo snapshot>` in every command.

### Ablations and controls

The single-GPU base configs `configs/sd35_ocr_1gpu.json` (OCR, lambda_R = 25) and
`configs/sd35_geneval_1gpu.json` (GenEval) are the ablation settings; each ablation changes one flag:

| Ablation | Flags |
|---|---|
| reward weight lambda_R | `--reward_weight {2.5,5,10,25,100}` |
| reference-head weight | `--gan_weight 0.5` |
| generator loss on the logits | `--generator_loss_type {non_saturating,JS,KL}` |
| reward-head temperature | `--reward_beta B` (warm-up with the same `--reward_beta`) |
| no reward-head warm-up | omit `--init_heads` |
| reward term only | `--gan_weight 0`, no `--pool` |
| reference term only | `--reward_weight 0` |
| frozen reward head (fixed learned reward) | `--freeze_reward_head` (needs `--init_heads`) |
| uncurated reference pool | `--pool_pick random --pool_r_min -1e9` |
| supervised fine-tuning on the references | `--sft_weight 1 --reward_weight 0 --gan_weight 0` |
| wall time and memory per phase | `--profile` |

## Citation

```bibtex
@article{zhu2026dualheads,
  title={DualHeads: Reward-tilted few-step diffusion made simple},
  author={Zhu, Yuanzhi and Tsonis, Eleftherios and Chehboune, Simo Alami and Wang, Xi and Lathuili{\`e}re, St{\'e}phane and Kalogeiton, Vicky},
  journal={arXiv preprint arXiv:2610.28858},
  year={2026}
}
```

## Acknowledgements

The reward scorers and the per-prompt advantage tracker come from
[Flow-GRPO](https://github.com/yifan123/flow_grpo) via [TDM-R1](https://github.com/Luo-Yihong/TDM-R1);
the SD3.5-M student starts from [TDM](https://huggingface.co/Luo-Yihong/TDM_sd3-5_lora). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Code is released under the [MIT License](LICENSE).
