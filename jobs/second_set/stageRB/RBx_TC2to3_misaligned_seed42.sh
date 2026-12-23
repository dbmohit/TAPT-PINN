#!/bin/sh
#PBS -N rx23s42
#PBS -P <PROJECT>
#PBS -l select=1:ncpus=6:ngpus=1:centos=icelake
#PBS -l walltime=01:00:00
#PBS -q high
#PBS -m bea
#PBS -M $USER@iitd.ac.in

####################### Environment ######################
echo "=========================================="
echo $PBS_JOBID
cat $PBS_NODEFILE
echo "=========================================="
cd $PBS_O_WORKDIR

module load apps/miniconda/24.7.1
source activate
conda activate tf_hpc

###########################################################
ulimit -s unlimited

# Stage RBx alignment control: TC2 -> TC3, full setting, source window 1 -> ALL target windows, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RBx_TC2to3_misaligned_seed42
cat > ./results/runs/RBx_TC2to3_misaligned_seed42/run_meta.json <<'META'
{
  "stage": "RBx",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "2",
  "seed": 42,
  "variant": "misaligned_control",
  "run_id": "RBx_TC2to3_misaligned_seed42",
  "output_dir": "./results/runs/RBx_TC2to3_misaligned_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "misaligned",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode misaligned \
    --skip_scratch \
    --output_dir ./results/runs/RBx_TC2to3_misaligned_seed42 \
    --seed 42

