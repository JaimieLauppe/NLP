#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${PROJECT_HOME:-${HOME}/nlp1}   # the folder that contains part3/ (set by the notebook)
FOLD=${FOLD:-0}
PARAPHRASE_MODEL=${PARAPHRASE_MODEL:-"DipperParaphraser"}
INPUT_PATH=${INPUT_PATH:-"part3/data/cross_validation_sets.pkl"}
OUTPUT_PATH=${OUTPUT_PATH:-"part3/data/paraphrases"}
NUM_SAMPLES_PER_CLASS=${NUM_SAMPLES_PER_CLASS:-100}

echo "Activating environment"
#Add the path to the virtual environment you have created
source "${VENV:-$HOME/envs/nlp1-2026}/bin/activate"
cd "${PROJECT_HOME}"

export HF_HOME=${HF_HOME:-/projects/0/gusr0466/$USER/hf_cache}   # DIPPER is ~45 GB: use project space, not home
export NLTK_DATA=${NLTK_DATA:-/projects/0/gusr0466/$USER/nltk_data}
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python -c "from huggingface_hub import snapshot_download; snapshot_download('kalpeshk2011/dipper-paraphraser-xxl', max_workers=1)"

echo "Starting paraphrasing"
python3 part3/utils/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}" \
  ${EXTRA_ARGS}

date '+[%H:%M:%S-%d/%m/%y]'
