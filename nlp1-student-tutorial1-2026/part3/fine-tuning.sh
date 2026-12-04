#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${PROJECT_HOME:-${HOME}/nlp1}   # the folder that contains part3/ (set by the notebook)
FOLD=${FOLD:-0}
MODEL_NAME=${MODEL_NAME:-"qwen-0.5b-instruct"}
INPUT_PATH=${INPUT_PATH:-"part3/data/cross_validation_sets.pkl"}
OUTPUT_DIR=${OUTPUT_DIR:-"part3/lora-models"}

echo "Activating environment"
#Add the path to the virtual environment you have created
source "${VENV:-$HOME/envs/nlp1-2026}/bin/activate"
cd "${PROJECT_HOME}"

echo "Starting fine-tuning"
python3 part3/utils/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --eval_strategy epoch --save_strategy no --logging_steps 20 \
  ${EXTRA_ARGS}   # e.g. "--r 16 --learning_rate 1e-4 --num_train_epochs 3 --fold 0"

date '+[%H:%M:%S-%d/%m/%y]'
