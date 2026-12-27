#!/bin/bash
# Pick-a-Pic v1 images shared by the multi-reward (SD3.5-M) and Z-Image runs: one original image per
# training prompt (the reference pool) and its counterpart from the same comparison (pairs for the
# reward-head warm-up). Reads exact byte ranges of the pinned dataset revision: <0.2 GB of metadata,
# ~68 GB of primary and ~99 GB of counterpart images. CPU only; rerun to resume.
#   bash scripts/pickapic_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}
python -m tools.select_pickapic_images --out $DATA/pickapic/selection
python -m tools.prepare_pickapic_dataset --index $DATA/pickapic/selection/selected.jsonl --out $DATA/pickapic/primary
python -m tools.prepare_pickapic_dataset --index $DATA/pickapic/selection/counterpart.jsonl \
    --out $DATA/pickapic/counterpart --counterpart
(cd $DATA && sha256sum -c --ignore-missing ../dataset/pickapic/checksums.sha256) || true
