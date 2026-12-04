#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${PROJECT_HOME:-${HOME}/nlp1}   # the folder that contains part3/ (set by the notebook)
INSTRUCTION_TYPE=${INSTRUCTION_TYPE:-"0-shot"}
MODEL_NAME=${MODEL_NAME:-"qwen-0.5b-instruct"}
FOLD=${FOLD:-0}
INPUT_PATH=${INPUT_PATH:-"part3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl"}
OUTPUT_PATH=${OUTPUT_PATH:-"part3/predictions/paraphrases"}

echo "Activating environment"
source "${VENV:-$HOME/envs/nlp1-2026}/bin/activate"
cd "${PROJECT_HOME}"

echo "Executing python script"
# Generating the in-distribution paraphrased predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  ${ADAPTER_PATH:+--adapter_path "${ADAPTER_PATH}"} \
  ${EXTRA_ARGS}

date '+[%H:%M:%S-%d/%m/%y]'
