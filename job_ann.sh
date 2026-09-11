#!/bin/bash
#SBATCH --account=m4310
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1

unset PYTHONPATH
eval "$(/pscratch/sd/s/scalandr/micromamba/bin/micromamba shell hook -s bash -r /pscratch/sd/s/scalandr/micromamba)"
micromamba activate env_torch

# TRAINING
# Usage: python training.py <model> <domain> <vertical> <stencil> <input_file_dir> <torch_model_dir>
# srun python -u training_4years.py \
python -u training_6years_CNV.py \
	-M ann \
	-d global  \
	-v global \
	-s 1  \
	-i /pscratch/sd/s/scalandr/gw_ml_model/files_generation/files_log_mask/CNV/  \
	-o /pscratch/sd/s/scalandr/gw_ml_model/torch_saved_models/log_mask/6years/CNV/
