#!/bin/bash
#PBS -l select=1:ncpus=8:mem=256gb:ngpus=0
#PBS -l walltime=00:15:00
#PBS -N M1000_es
#PBS -J 5-10
#PBS -o run_scMNC/logs/test.log
#PBS -e run_scMNC/logs/test.err

set -e

eval "$(~/anaconda3/bin/conda shell.bash hook)"
module load R/4.4.1-gfbf-2023b
source activate mvvae
cd mmvmvae

k_values=(10 15 20 25 30)
phi_values=(0 100 500 1000 5000 10000)
repeat_values=(1 2 3 4 5)
task_index=$((PBS_ARRAY_INDEX - 1))

if (( task_index < 0 || task_index >= ${#k_values[@]} * ${#phi_values[@]} * ${#repeat_values[@]} )); then
    echo "PBS_ARRAY_INDEX must be between 1 and 125." >&2
    exit 1
fi

combination_index=$((task_index / ${#repeat_values[@]}))
repeat_index=$((task_index % ${#repeat_values[@]}))
k_index=$((combination_index / ${#phi_values[@]}))
phi_index=$((combination_index % ${#phi_values[@]}))
k_val=${k_values[$k_index]}
phi_value=${phi_values[$phi_index]}
repeat=${repeat_values[$repeat_index]}

python run_scMNC/resnmtf_comparison.py \
    --k-val "$k_val" \
    --phi 0 "$phi_value" 0 0 \
    --seed "$repeat" \
    --output "run_scMNC/results/resnmtf_comparison_metrics_k${k_val}_phi${phi_value}_repeat${repeat}.csv" \
    --classifier-checkpoint "trained_classifiers/scMNC_cpu/last.ckpt"