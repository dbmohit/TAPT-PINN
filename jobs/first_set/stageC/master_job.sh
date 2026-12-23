#!/bin/sh
#PBS -N pinn_au_8x128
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

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 1) -> TC3, seed 42
# Source Stage-B run: ./results/runs/B_TC1to2_strat1_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed42
cat > ./results/runs/C_TC2to3_chainB_strat1_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat1,seed42)",
  "strategy": "1",
  "seed": 42,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat1_seed42",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat1_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed42/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat1_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat1_seed42/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat1_seed42/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat1_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 1) -> TC3, seed 43
# Source Stage-B run: ./results/runs/B_TC1to2_strat1_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed43
cat > ./results/runs/C_TC2to3_chainB_strat1_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat1,seed42)",
  "strategy": "1",
  "seed": 43,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat1_seed43",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat1_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed43/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat1_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat1_seed43/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat1_seed43/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat1_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 1) -> TC3, seed 44
# Source Stage-B run: ./results/runs/B_TC1to2_strat1_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed44
cat > ./results/runs/C_TC2to3_chainB_strat1_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat1,seed42)",
  "strategy": "1",
  "seed": 44,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat1_seed44",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat1_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat1_seed44/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat1_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat1_seed44/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat1_seed44/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat1_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 2) -> TC3, seed 42
# Source Stage-B run: ./results/runs/B_TC1to2_strat2_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed42
cat > ./results/runs/C_TC2to3_chainB_strat2_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat2,seed42)",
  "strategy": "2",
  "seed": 42,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat2_seed42",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat2_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed42/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat2_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat2_seed42/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat2_seed42/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat2_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 2) -> TC3, seed 43
# Source Stage-B run: ./results/runs/B_TC1to2_strat2_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed43
cat > ./results/runs/C_TC2to3_chainB_strat2_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat2,seed42)",
  "strategy": "2",
  "seed": 43,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat2_seed43",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat2_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed43/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat2_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat2_seed43/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat2_seed43/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat2_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 2) -> TC3, seed 44
# Source Stage-B run: ./results/runs/B_TC1to2_strat2_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed44
cat > ./results/runs/C_TC2to3_chainB_strat2_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat2,seed42)",
  "strategy": "2",
  "seed": 44,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat2_seed44",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat2_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat2_seed44/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat2_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat2_seed44/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat2_seed44/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat2_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 3) -> TC3, seed 42
# Source Stage-B run: ./results/runs/B_TC1to2_strat3_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed42
cat > ./results/runs/C_TC2to3_chainB_strat3_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat3,seed42)",
  "strategy": "3",
  "seed": 42,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat3_seed42",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat3_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed42/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat3_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat3_seed42/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat3_seed42/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat3_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 3) -> TC3, seed 43
# Source Stage-B run: ./results/runs/B_TC1to2_strat3_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed43
cat > ./results/runs/C_TC2to3_chainB_strat3_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat3,seed42)",
  "strategy": "3",
  "seed": 43,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat3_seed43",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat3_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed43/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat3_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat3_seed43/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat3_seed43/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat3_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat 3) -> TC3, seed 44
# Source Stage-B run: ./results/runs/B_TC1to2_strat3_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed44
cat > ./results/runs/C_TC2to3_chainB_strat3_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(strat3,seed42)",
  "strategy": "3",
  "seed": 44,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_strat3_seed44",
  "output_dir": "./results/runs/C_TC2to3_chainB_strat3_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_strat3_seed44/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_strat3_seed42/tl_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_strat3_seed44/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/C_TC2to3_chainB_strat3_seed44/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_strat3_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat unified) -> TC3, seed 42
# Source Stage-B run: ./results/runs/B_TC1to2_stratunified_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed42
cat > ./results/runs/C_TC2to3_chainB_stratunified_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(stratunified,seed42)",
  "strategy": "unified",
  "seed": 42,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_stratunified_seed42",
  "output_dir": "./results/runs/C_TC2to3_chainB_stratunified_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed42/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_stratunified_seed42/unified_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_stratunified_seed42/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_unified.py \
    --source_dir ./results/runs/C_TC2to3_chainB_stratunified_seed42/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_stratunified_seed42 \
    --seed 42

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

###########################################################
ulimit -s unlimited

# Stage C(a) chained TL: (TC1->TC2 from Stage B, strat unified) -> TC3, seed 44
# Source Stage-B run: ./results/runs/B_TC1to2_stratunified_seed42
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed44
cat > ./results/runs/C_TC2to3_chainB_stratunified_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "B-TC2-chain(stratunified,seed42)",
  "strategy": "unified",
  "seed": 44,
  "variant": "chained_from_B_TC2",
  "run_id": "C_TC2to3_chainB_stratunified_seed44",
  "output_dir": "./results/runs/C_TC2to3_chainB_stratunified_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
mkdir -p ./results/runs/C_TC2to3_chainB_stratunified_seed44/_src_stage
for k in 1 2 3 4; do
    cp ./results/runs/B_TC1to2_stratunified_seed42/unified_model${k}_tc2.h5 ./results/runs/C_TC2to3_chainB_stratunified_seed44/_src_stage/model${k}_test2.h5
done
python3 py_script/adv_tl_unified.py \
    --source_dir ./results/runs/C_TC2to3_chainB_stratunified_seed44/_src_stage \
    --source_test 2 \
    --target_test 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_chainB_stratunified_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 1, seed 42
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat1_seed42
cat > ./results/runs/C_TC2to3_fromPT_strat1_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "1",
  "seed": 42,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat1_seed42",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat1_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat1_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 1, seed 43
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat1_seed43
cat > ./results/runs/C_TC2to3_fromPT_strat1_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "1",
  "seed": 43,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat1_seed43",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat1_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat1_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 1, seed 44
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat1_seed44
cat > ./results/runs/C_TC2to3_fromPT_strat1_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "1",
  "seed": 44,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat1_seed44",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat1_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 1 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat1_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 2, seed 42
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat2_seed42
cat > ./results/runs/C_TC2to3_fromPT_strat2_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "2",
  "seed": 42,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat2_seed42",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat2_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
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
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat2_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 2, seed 43
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat2_seed43
cat > ./results/runs/C_TC2to3_fromPT_strat2_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "2",
  "seed": 43,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat2_seed43",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat2_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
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
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat2_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 2, seed 44
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat2_seed44
cat > ./results/runs/C_TC2to3_fromPT_strat2_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "2",
  "seed": 44,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat2_seed44",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat2_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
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
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat2_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 3, seed 42
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat3_seed42
cat > ./results/runs/C_TC2to3_fromPT_strat3_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "3",
  "seed": 42,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat3_seed42",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat3_seed42",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat3_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 3, seed 43
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat3_seed43
cat > ./results/runs/C_TC2to3_fromPT_strat3_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "3",
  "seed": 43,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat3_seed43",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat3_seed43",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat3_seed43 \
    --seed 43

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy 3, seed 44
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_strat3_seed44
cat > ./results/runs/C_TC2to3_fromPT_strat3_seed44/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "3",
  "seed": 44,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_strat3_seed44",
  "output_dir": "./results/runs/C_TC2to3_fromPT_strat3_seed44",
  "prediction_file": "predictions_tl.npy"
}
META
python3 py_script/adv_tl_fixed.py \
    --source_dir ./results/runs/A_PT-TC2_seed42 \
    --source_test 2 \
    --target_test 3 \
    --strategy 3 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --skip_scratch \
    --output_dir ./results/runs/C_TC2to3_fromPT_strat3_seed44 \
    --seed 44

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy unified, seed 42
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_stratunified_seed42
cat > ./results/runs/C_TC2to3_fromPT_stratunified_seed42/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "unified",
  "seed": 42,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_stratunified_seed42",
  "output_dir": "./results/runs/C_TC2to3_fromPT_stratunified_seed42",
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
    --output_dir ./results/runs/C_TC2to3_fromPT_stratunified_seed42 \
    --seed 42

###########################################################
ulimit -s unlimited

# Stage C(b) chained TL: PT-TC2 (Stage A) -> TC3, strategy unified, seed 43
# Source: ./results/runs/A_PT-TC2_seed42 (model{k}_test2.h5)
mkdir -p ./results/runs/C_TC2to3_fromPT_stratunified_seed43
cat > ./results/runs/C_TC2to3_fromPT_stratunified_seed43/run_meta.json <<'META'
{
  "stage": "C",
  "test_case": 3,
  "source": "PT-TC2(seed42)",
  "strategy": "unified",
  "seed": 43,
  "variant": "chained_from_PT_TC2",
  "run_id": "C_TC2to3_fromPT_stratunified_seed43",
  "output_dir": "./results/runs/C_TC2to3_fromPT_stratunified_seed43",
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
    --output_dir ./results/runs/C_TC2to3_fromPT_stratunified_seed43 \
    --seed 43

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
