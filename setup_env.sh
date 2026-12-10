#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/setup_env.log) 2>&1
# Use the same module stack as the compute jobs.
module purge
module load GCCcore/13.2.0 Python/3.11.5
export PIP_CACHE_DIR="/scratch/user/$USER/PIP_CACHE"
python - <<'PY'
import sys
if sys.version_info[:2] not in ((3, 10), (3, 11)):
    raise SystemExit('Load a Python 3.10 or 3.11 module first; current: ' + sys.version)
PY
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.4.1' 'torchvision==0.19.1' --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'numpy<2' 'braceexpand==0.1.7' 'colorama==0.4.6' 'ftfy==6.1.1' 'huggingface-hub>=0.23.2,<1.0' 'safetensors>=0.4.5' 'timm==0.9.7' 'transformers==4.46.3' 'webdataset==0.2.57' 'accelerate==0.31.0' 'libauc==1.4.0' 'pandas' 'scipy' 'scikit-learn' 'pillow' 'tqdm' 'opencv-python-headless<4.12'
python -c 'import torch, torchvision, transformers, timm; print("Versions:", torch.__version__, torchvision.__version__, transformers.__version__, timm.__version__)'
python -m pip check
python -m pip freeze > requirements_grace.lock.txt
echo 'Environment installed. GPU availability must be checked on a GPU node.'
