#!/bin/sh
#PBS -N aT2s44
#PBS -P <PROJECT>
#PBS -l select=1:ncpus=6:ngpus=1:centos=icelake
#PBS -l walltime=00:50:00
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

# Stage A pretrain from scratch: TC2, 6000 epochs, seed 44
mkdir -p ./results/runs/A_PT-TC2_seed44
cat > ./results/runs/A_PT-TC2_seed44/run_meta.json <<'META'
{
  "stage": "A",
  "test_case": 2,
  "source": "scratch",
  "strategy": "none",
  "seed": 44,
  "variant": "",
  "run_id": "A_PT-TC2_seed44",
  "output_dir": "./results/runs/A_PT-TC2_seed44",
  "prediction_file": "predictions_test2_epochs6000_npde100000_nic10000.npy"
}
META
python3 py_script/adv_used.py \
    --test_case 2 \
    --epochs 6000 \
    --n_layers 6 \
    --n_units 64 \
    --n_pde 200000 \
    --n_iv 20000 \
    --output_dir ./results/runs/A_PT-TC2_seed44 \
    --skip_numerical \
    --seed 44
