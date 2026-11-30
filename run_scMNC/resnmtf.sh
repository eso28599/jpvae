#!/bin/bash
#PBS -l select=1:ncpus=8:mem=256gb:ngpus=1
#PBS -l walltime=00:10:00
#PBS -N M1000_es
#PBS -o run_scMNC/logs/test.log
#PBS -e run_scMNC/logs/test.err


eval "$(~/anaconda3/bin/conda shell.bash hook)"
module load R/4.4.1-gfbf-2023b
source activate mvvae
cd mmvmvae

python run_scMNC/resnmtf_comparison.py --k-val 10 --phi 0 100 0 0 --classifier-checkpoint "trained_classifiers/scMNC/last.ckpt"