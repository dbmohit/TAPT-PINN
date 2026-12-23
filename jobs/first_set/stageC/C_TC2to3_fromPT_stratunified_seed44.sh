#!/bin/sh
#PBS -N cPus44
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

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy unified, seed 44
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_stratunified_seed44
cat > ./results/runs/C_TC2to3_fromPT_stratunified_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "unified",
  "seed": 44,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_stratunified_seed44",
  "output_dir": "./results/runs/C_TC2to3_fromPT_stratunified_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_unified.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_stratunified_seed44 \
    --seed 44
