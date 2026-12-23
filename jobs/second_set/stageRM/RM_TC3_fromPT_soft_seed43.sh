#!/bin/sh
#PBS -N rmPss43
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

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=soft, strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_soft_seed43
cat > ./results/runs/RM_TC3_fromPT_soft_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_soft_seed43",
  "output_dir": "./results/runs/RM_TC3_fromPT_soft_seed43",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "soft",
  "bound_weight": 1.0,
  "source": "PT-TC2(seed42)",
  "strategy": "2",
  "prediction_file": "predictions_tl.npy"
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
    --transfer_mode matched \
    --bound_mode soft \
    --bound_weight 1.0 \
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_soft_seed43 \
    --seed 43

