#!/bin/bash
#SBATCH --account=m4310
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --time=28:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1

eval "$(/pscratch/sd/s/scalandr/micromamba/bin/micromamba shell hook -s bash -r /pscratch/sd/s/scalandr/micromamba)"
micromamba activate env_torch

# TRAINING
# Usage: python training.py <model> <domain> <vertical> <stencil> <input_file_dir> <torch_model_dir>
srun python -u training.py \
	-M ann \
	-d global  \
	-v global \
	-s 1  \
	-i /pscratch/sd/s/scalandr/training/files_generation/files_per_level/  \
	-o /pscratch/sd/s/scalandr/training/torch_saved_models/ 
