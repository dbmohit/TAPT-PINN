#!/bin/sh
#PBS -N rb13Ss44
#PBS -P <PROJECT>
#PBS -l select=1:ncpus=6:ngpus=1:centos=icelake
#PBS -l walltime=02:30:00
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

# Stage RB transfer ablation: TC1 -> TC3, arm=noSplit (pcgrad=True, K=1, transfer_mode=whole), strategy 2, seed 44
# Source: ./results/runs/RA_PT-TC1_noSplit_seed42
mkdir -p ./results/runs/RB_TC1to3_noSplit_seed44
cat > ./results/runs/RB_TC1to3_noSplit_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=noSplit)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_noSplit_seed44",
  "output_dir": "./results/runs/RB_TC1to3_noSplit_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "noSplit",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 1,
  "transfer_mode": "whole",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/RA_PT-TC1_noSplit_seed42 \
    --source_test 1 \
    --target_test 3 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 1 \
    --transfer_mode whole \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_noSplit_seed44 \
    --seed 44

