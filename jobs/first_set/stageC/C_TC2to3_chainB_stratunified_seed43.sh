#!/bin/sh
#PBS -N cCus43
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

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat unified) -> TC3, seed 43
# Source Stage-B run: ./results/runs/B_TC1to2_stratunified_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed43
cat > ./results/runs/C_TC2to3_chainB_stratunified_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(stratunified,seed42)",
  "strategy": "unified",
  "seed": 43,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_stratunified_seed43",
  "output_dir": "./results/runs/C_TC2to3_chainB_stratunified_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed43/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_stratunified_seed42/unified_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_stratunified_seed43/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_unified.py \
    --source_dir ./results/runs/C_TC2to3_chainB_stratunified_seed43/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_stratunified_seed43 \
    --seed 43
