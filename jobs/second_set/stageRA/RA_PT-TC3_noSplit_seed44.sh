#!/bin/sh
#PBS -N ra3Ss44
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

# Stage RA pretrain ablation: TC3, arm=noSplit (pcgrad=True, K=1), 6000 epochs, seed 44
mkdir -p ./results/runs/RA_PT-TC3_noSplit_seed44
cat > ./results/runs/RA_PT-TC3_noSplit_seed44/run_meta.json <<'META'
{
  "stage": "RA",
  "test_case": 3,
  "source": "scratch",
  "strategy": "none",
  "seed": 44,
  "variant": "ablation_pretrain",
  "run_id": "RA_PT-TC3_noSplit_seed44",
  "output_dir": "./results/runs/RA_PT-TC3_noSplit_seed44",
  "prediction_file": "predictions_test3_epochs6000.npy",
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
    --test_case 3 \
    --epochs 6000 \
    --n_layers 6 \
    --n_units 64 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_windows 1 \
    --output_dir ./results/runs/RA_PT-TC3_noSplit_seed44 \
    --skip_numerical \
    --seed 44

