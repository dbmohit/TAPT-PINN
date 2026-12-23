#!/bin/sh
#PBS -N rbMK4
#PBS -P <PROJECT>
#PBS -l select=1:ncpus=6:ngpus=1:centos=amdepyc
#PBS -l walltime=10:00:00
#PBS -q scai_q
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

# Stage RB, K=4 arms (full + noPC), all 3 paths: 18 runs, ~18 min each
# 18 run(s) in this bundle, each writing its own results folder:
#   RB_TC1to2_full_seed42
#   RB_TC1to2_full_seed43
#   RB_TC1to2_full_seed44
#   RB_TC1to2_noPC_seed42
#   RB_TC1to2_noPC_seed43
#   RB_TC1to2_noPC_seed44
#   RB_TC1to3_full_seed42
#   RB_TC1to3_full_seed43
#   RB_TC1to3_full_seed44
#   RB_TC1to3_noPC_seed42
#   RB_TC1to3_noPC_seed43
#   RB_TC1to3_noPC_seed44
#   RB_TC2to3_full_seed42
#   RB_TC2to3_full_seed43
#   RB_TC2to3_full_seed44
#   RB_TC2to3_noPC_seed42
#   RB_TC2to3_noPC_seed43
#   RB_TC2to3_noPC_seed44

###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_full_seed42
cat > ./results/runs/RB_TC1to2_full_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_full_seed42",
  "output_dir": "./results/runs/RB_TC1to2_full_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_full_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_full_seed43
cat > ./results/runs/RB_TC1to2_full_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_full_seed43",
  "output_dir": "./results/runs/RB_TC1to2_full_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_full_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_full_seed44
cat > ./results/runs/RB_TC1to2_full_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_full_seed44",
  "output_dir": "./results/runs/RB_TC1to2_full_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_full_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_noPC_seed42
cat > ./results/runs/RB_TC1to2_noPC_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_noPC_seed42",
  "output_dir": "./results/runs/RB_TC1to2_noPC_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_noPC_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_noPC_seed43
cat > ./results/runs/RB_TC1to2_noPC_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_noPC_seed43",
  "output_dir": "./results/runs/RB_TC1to2_noPC_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_noPC_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC2, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to2_noPC_seed44
cat > ./results/runs/RB_TC1to2_noPC_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 2,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to2_noPC_seed44",
  "output_dir": "./results/runs/RB_TC1to2_noPC_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_noPC_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_full_seed42
cat > ./results/runs/RB_TC1to3_full_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_full_seed42",
  "output_dir": "./results/runs/RB_TC1to3_full_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_full_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_full_seed43
cat > ./results/runs/RB_TC1to3_full_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_full_seed43",
  "output_dir": "./results/runs/RB_TC1to3_full_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_full_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_full_seed44
cat > ./results/runs/RB_TC1to3_full_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=full)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_full_seed44",
  "output_dir": "./results/runs/RB_TC1to3_full_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_full_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_noPC_seed42
cat > ./results/runs/RB_TC1to3_noPC_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_noPC_seed42",
  "output_dir": "./results/runs/RB_TC1to3_noPC_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_noPC_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_noPC_seed43
cat > ./results/runs/RB_TC1to3_noPC_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_noPC_seed43",
  "output_dir": "./results/runs/RB_TC1to3_noPC_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_noPC_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC1 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC1_seed42
mkdir -p ./results/runs/RB_TC1to3_noPC_seed44
cat > ./results/runs/RB_TC1to3_noPC_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC1(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_single_hop",
  "run_id": "RB_TC1to3_noPC_seed44",
  "output_dir": "./results/runs/RB_TC1to3_noPC_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
  "bound_weight": 1.0
}
META
python3 rerun_exp/py_script/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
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
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to3_noPC_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_full_seed42
cat > ./results/runs/RB_TC2to3_full_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=full)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_full_seed42",
  "output_dir": "./results/runs/RB_TC2to3_full_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_full_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_full_seed43
cat > ./results/runs/RB_TC2to3_full_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=full)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_full_seed43",
  "output_dir": "./results/runs/RB_TC2to3_full_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_full_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=full (pcgrad=True, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_full_seed44
cat > ./results/runs/RB_TC2to3_full_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=full)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_full_seed44",
  "output_dir": "./results/runs/RB_TC2to3_full_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "full",
  "route": "transfer",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_full_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_noPC_seed42
cat > ./results/runs/RB_TC2to3_noPC_seed42/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 42,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_noPC_seed42",
  "output_dir": "./results/runs/RB_TC2to3_noPC_seed42",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_noPC_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_noPC_seed43
cat > ./results/runs/RB_TC2to3_noPC_seed43/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 43,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_noPC_seed43",
  "output_dir": "./results/runs/RB_TC2to3_noPC_seed43",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_noPC_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RB transfer ablation: TC2 -> TC3, arm=noPC (pcgrad=False, K=4, transfer_mode=matched), strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RB_TC2to3_noPC_seed44
cat > ./results/runs/RB_TC2to3_noPC_seed44/run_meta.json <<'META'
{
  "stage": "RB",
  "test_case": 3,
  "source": "PT-TC2(seed42,arm=noPC)",
  "strategy": "2",
  "seed": 44,
  "variant": "ablation_transfer_fromPT",
  "run_id": "RB_TC2to3_noPC_seed44",
  "output_dir": "./results/runs/RB_TC2to3_noPC_seed44",
  "prediction_file": "predictions_tl.npy",
  "arm": "noPC",
  "route": "transfer",
  "pcgrad": false,
  "n_windows": 4,
  "transfer_mode": "matched",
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
    --transfer_mode matched \
    --no_pcgrad \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC2to3_noPC_seed44 \
    --seed 44

