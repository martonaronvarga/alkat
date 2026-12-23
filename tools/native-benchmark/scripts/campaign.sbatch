#!/usr/bin/env bash
#SBATCH --job-name=alkat-campaign
#SBATCH --partition=hpc2019
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
case "$1" in
    pilot|measure) ;;
    *) exit 2 ;;
esac
sha256sum -c binary.sha256
python3 -B -u scripts/campaign_scaling.py "$1" "$1-$SLURM_JOB_ID" --binary ./campaign
