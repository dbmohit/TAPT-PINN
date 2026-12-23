#!/bin/sh
#PBS -N rmM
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

# Stage RM monotonicity: 18 runs (9 x ~22 min + 9 x ~18 min)
# 18 run(s) in this bundle, each writing its own results folder:
#   RM_TC3_scratch_none_seed42
#   RM_TC3_scratch_none_seed43
#   RM_TC3_scratch_none_seed44
#   RM_TC3_scratch_soft_seed42
#   RM_TC3_scratch_soft_seed43
#   RM_TC3_scratch_soft_seed44
#   RM_TC3_scratch_hard_seed42
#   RM_TC3_scratch_hard_seed43
#   RM_TC3_scratch_hard_seed44
#   RM_TC3_fromPT_none_seed42
#   RM_TC3_fromPT_none_seed43
#   RM_TC3_fromPT_none_seed44
#   RM_TC3_fromPT_soft_seed42
#   RM_TC3_fromPT_soft_seed43
#   RM_TC3_fromPT_soft_seed44
#   RM_TC3_fromPT_hard_seed42
#   RM_TC3_fromPT_hard_seed43
#   RM_TC3_fromPT_hard_seed44

###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=none, 6000 epochs, seed 42
mkdir -p ./results/runs/RM_TC3_scratch_none_seed42
cat > ./results/runs/RM_TC3_scratch_none_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_none_seed42",
  "output_dir": "./results/runs/RM_TC3_scratch_none_seed42",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "none",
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
    --output_dir ./results/runs/RM_TC3_scratch_none_seed42 \
    --skip_numerical \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=none, 6000 epochs, seed 43
mkdir -p ./results/runs/RM_TC3_scratch_none_seed43
cat > ./results/runs/RM_TC3_scratch_none_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_none_seed43",
  "output_dir": "./results/runs/RM_TC3_scratch_none_seed43",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "none",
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
    --output_dir ./results/runs/RM_TC3_scratch_none_seed43 \
    --skip_numerical \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=none, 6000 epochs, seed 44
mkdir -p ./results/runs/RM_TC3_scratch_none_seed44
cat > ./results/runs/RM_TC3_scratch_none_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_none_seed44",
  "output_dir": "./results/runs/RM_TC3_scratch_none_seed44",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "none",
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
    --output_dir ./results/runs/RM_TC3_scratch_none_seed44 \
    --skip_numerical \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=soft, 6000 epochs, seed 42
mkdir -p ./results/runs/RM_TC3_scratch_soft_seed42
cat > ./results/runs/RM_TC3_scratch_soft_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_soft_seed42",
  "output_dir": "./results/runs/RM_TC3_scratch_soft_seed42",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "soft",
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
    --bound_mode soft \
    --bound_weight 1.0 \
    --output_dir ./results/runs/RM_TC3_scratch_soft_seed42 \
    --skip_numerical \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=soft, 6000 epochs, seed 43
mkdir -p ./results/runs/RM_TC3_scratch_soft_seed43
cat > ./results/runs/RM_TC3_scratch_soft_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_soft_seed43",
  "output_dir": "./results/runs/RM_TC3_scratch_soft_seed43",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "soft",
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
    --bound_mode soft \
    --bound_weight 1.0 \
    --output_dir ./results/runs/RM_TC3_scratch_soft_seed43 \
    --skip_numerical \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=soft, 6000 epochs, seed 44
mkdir -p ./results/runs/RM_TC3_scratch_soft_seed44
cat > ./results/runs/RM_TC3_scratch_soft_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_soft_seed44",
  "output_dir": "./results/runs/RM_TC3_scratch_soft_seed44",
  "arm": "full",
  "route": "scratch",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "",
  "bound_mode": "soft",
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
    --bound_mode soft \
    --bound_weight 1.0 \
    --output_dir ./results/runs/RM_TC3_scratch_soft_seed44 \
    --skip_numerical \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=hard, 6000 epochs, seed 42
mkdir -p ./results/runs/RM_TC3_scratch_hard_seed42
cat > ./results/runs/RM_TC3_scratch_hard_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_hard_seed42",
  "output_dir": "./results/runs/RM_TC3_scratch_hard_seed42",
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
    --output_dir ./results/runs/RM_TC3_scratch_hard_seed42 \
    --skip_numerical \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 from scratch, bound_mode=hard, 6000 epochs, seed 43
mkdir -p ./results/runs/RM_TC3_scratch_hard_seed43
cat > ./results/runs/RM_TC3_scratch_hard_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_scratch",
  "run_id": "RM_TC3_scratch_hard_seed43",
  "output_dir": "./results/runs/RM_TC3_scratch_hard_seed43",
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
    --output_dir ./results/runs/RM_TC3_scratch_hard_seed43 \
    --skip_numerical \
    --seed 43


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


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=none, strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_none_seed42
cat > ./results/runs/RM_TC3_fromPT_none_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_none_seed42",
  "output_dir": "./results/runs/RM_TC3_fromPT_none_seed42",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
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
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_none_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=none, strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_none_seed43
cat > ./results/runs/RM_TC3_fromPT_none_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_none_seed43",
  "output_dir": "./results/runs/RM_TC3_fromPT_none_seed43",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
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
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_none_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=none, strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_none_seed44
cat > ./results/runs/RM_TC3_fromPT_none_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_none_seed44",
  "output_dir": "./results/runs/RM_TC3_fromPT_none_seed44",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "none",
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
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_none_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=soft, strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_soft_seed42
cat > ./results/runs/RM_TC3_fromPT_soft_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_soft_seed42",
  "output_dir": "./results/runs/RM_TC3_fromPT_soft_seed42",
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
    --output_dir ./results/runs/RM_TC3_fromPT_soft_seed42 \
    --seed 42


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


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=soft, strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_soft_seed44
cat > ./results/runs/RM_TC3_fromPT_soft_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_soft_seed44",
  "output_dir": "./results/runs/RM_TC3_fromPT_soft_seed44",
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
    --output_dir ./results/runs/RM_TC3_fromPT_soft_seed44 \
    --seed 44


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=hard, strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_hard_seed42
cat > ./results/runs/RM_TC3_fromPT_hard_seed42/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 42,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_hard_seed42",
  "output_dir": "./results/runs/RM_TC3_fromPT_hard_seed42",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "hard",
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
    --bound_mode hard \
    --bound_weight 1.0 \
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_hard_seed42 \
    --seed 42


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=hard, strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_hard_seed43
cat > ./results/runs/RM_TC3_fromPT_hard_seed43/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 43,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_hard_seed43",
  "output_dir": "./results/runs/RM_TC3_fromPT_hard_seed43",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "hard",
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
    --bound_mode hard \
    --bound_weight 1.0 \
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_hard_seed43 \
    --seed 43


###########################################################
ulimit -s unlimited

# Stage RM monotonicity: TC3 via TL from pretrained TC2, bound_mode=hard, strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42
mkdir -p ./results/runs/RM_TC3_fromPT_hard_seed44
cat > ./results/runs/RM_TC3_fromPT_hard_seed44/run_meta.json <<'META'
{
  "stage": "RM",
  "test_case": 3,
  "seed": 44,
  "variant": "monotonicity_fromPT",
  "run_id": "RM_TC3_fromPT_hard_seed44",
  "output_dir": "./results/runs/RM_TC3_fromPT_hard_seed44",
  "arm": "full",
  "route": "fromPT",
  "pcgrad": true,
  "n_windows": 4,
  "transfer_mode": "matched",
  "bound_mode": "hard",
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
    --bound_mode hard \
    --bound_weight 1.0 \
    --skip_scratch \
    --output_dir ./results/runs/RM_TC3_fromPT_hard_seed44 \
    --seed 44

