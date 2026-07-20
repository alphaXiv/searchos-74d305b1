#!/usr/bin/env bash
set -euo pipefail

python -m pip install --quiet --disable-pip-version-check \
  'transformers==4.53.3' 'accelerate>=1.8,<2' 'huggingface_hub>=0.33,<1' \
  'pandas>=2,<3' 'numpy>=1.26,<3' 'dateparser>=1.2,<2'
python -m pip install --quiet --disable-pip-version-check -e '.[eval]'

echo "REPRO_ENV_BEGIN"
python --version
nvidia-smi --query-gpu=name --format=csv,noheader
echo "REPRO_ENV_END"
python -m reproduction.schedule_eval
