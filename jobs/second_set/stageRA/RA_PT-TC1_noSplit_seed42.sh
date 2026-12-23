#!/bin/sh
#PBS -N ra1Ss42
#PBS -P <PROJECT>
#PBS -l select=1:ncpus=6:ngpus=1:centos=icelake
#PBS -l walltime=03:00:00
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

# Stage RA pretrain ablation: TC1, arm=noSplit (pcgrad=True, K=1), 6000 epochs, seed 42
mkdir -p ./results/runs/RA_PT-TC1_noSplit_seed42
cat > ./results/runs/RA_PT-TC1_noSplit_seed42/run_meta.json <<'META'
{
  "stage": "RA",
  "test_case": 1,
  "source": "scratch",
  "strategy": "none",
  "seed": 42,
  "variant": "ablation_pretrain",
  "run_id": "RA_PT-TC1_noSplit_seed42",
  "output_dir": "./results/runs/RA_PT-TC1_noSplit_seed42",
  "prediction_file": "predictions_test1_epochs6000.npy",
  "arm": "noSplit",
  "route": "pretrain",
  "pcgrad": true,
  "n_windows": 1,
  "transfer_mode": "",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_ablate.py \
    --test_case 1 \
    --epochs 6000 \
    --n_layers 6 \
    --n_units 64 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_windows 1 \
    --output_dir ./results/runs/RA_PT-TC1_noSplit_seed42 \
    --skip_numerical \
    --seed 42

