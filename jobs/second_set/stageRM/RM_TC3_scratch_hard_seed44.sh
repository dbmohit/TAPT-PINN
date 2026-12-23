#!/bin/sh
#PBS -N rmShs44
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

# Stage RM monotonicity: TC3 from scratch, bound_mode=hard, 6000 epochs, seed 44
mkdir -p ./results/runs/RM_TC3_scratch_hard_seed44
cat > ./results/runs/RM_TC3_scratch_hard_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_hard_seed44",
  "output_dir": "./results/runs/RM_TC3_scratch_hard_seed44",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "hard",
  "bound_weight": 1.0,
  "source": "scratch",
  "strategy": "none",
  "prediction_file": "predictions_test3_epochs6000.npy"
}
META
python3 rerun_exp/py_script/adv_ablate.py \
    --test_case 3 \
    --epochs 6000 \
    --n_layers 6 \
    --n_units 64 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_windows 4 \
    --bound_mode hard \
    --bound_weight 1.0 \
    --output_dir ./results/runs/RM_TC3_scratch_hard_seed44 \
    --skip_numerical \
    --seed 44

