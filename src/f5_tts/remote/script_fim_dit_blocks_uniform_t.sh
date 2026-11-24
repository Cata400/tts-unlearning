#!/bin/bash
#SBATCH --job-name=catalin_fim_uniform_t
#SBATCH --time=999:00:00  # hh:mm:ss . It is usually a good idea to limit your job.
#SBATCH --output=./remote/logs/output_%A.log   # %x_%j_%N.log # %A is the job id
#SBATCH --error=./remote/logs/error_%A.log  # %x_%j_%N.log # %A is the job id
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -p supermicro

# Usage (from src/f5_tts): sbatch remote/script_fim_dit_blocks_uniform_t.sh CONFIG
CONFIG="${1:?Usage: sbatch remote/script_fim_dit_blocks_uniform_t.sh CONFIG}"
echo "CONFIG: $CONFIG"

source /etc/profile.d/modules.sh
module load anaconda/3
module load cuda/12.6-9.5
conda activate f5-tts

python3 ./utils/fim_dit_blocks_uniform_t.py --config_name "$CONFIG"
