#!/bin/sh
# Stage RM -- TC3 monotonicity / boundedness. Run AFTER Stage A.
# Submit from the REPO ROOT (the jobs do `cd $PBS_O_WORKDIR` and use
# ./results/runs/... and rerun_exp/py_script/... relative to it).

# Depends on: A_PT-TC2_seed42 (existing) for the fromPT route.
# 18 jobs: TC3 x {scratch, fromPT} x {none, soft, hard} x 3 seeds, full setting (K=4 + PCGrad).
# RM_TC3_scratch_none_seed* duplicates A_PT-TC3_seed* by construction (free reproducibility check).

qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_none_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_none_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_none_seed44.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_soft_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_soft_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_soft_seed44.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_hard_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_hard_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_scratch_hard_seed44.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_none_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_none_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_none_seed44.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_soft_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_soft_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_soft_seed44.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_hard_seed42.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_hard_seed43.sh
qsub rerun_exp/jobs/stageRM/RM_TC3_fromPT_hard_seed44.sh

# ---- OR: one job that runs the whole chunk sequentially -------------
# (same runs, same output folders -- just fewer queue slots)
# qsub rerun_exp/jobs/stageRM/master_job_RM.sh
