#!/bin/sh
# Stage RBx -- temporal-alignment control (optional). Run AFTER Stage A.
# Submit from the REPO ROOT (the jobs do `cd $PBS_O_WORKDIR` and use
# ./results/runs/... and rerun_exp/py_script/... relative to it).

# Depends on: A_PT-TC1_seed42, A_PT-TC2_seed42 (existing).
# 6 jobs: {TC1->2, TC2->3} x misaligned x 3 seeds, full setting.
# Loads source window 1 into ALL four target windows: same pretrained weight,
# wrong time window. Compare against the matched `full` arm of Stage RB.

qsub rerun_exp/jobs/stageRB/RBx_TC1to2_misaligned_seed42.sh
qsub rerun_exp/jobs/stageRB/RBx_TC1to2_misaligned_seed43.sh
qsub rerun_exp/jobs/stageRB/RBx_TC1to2_misaligned_seed44.sh
qsub rerun_exp/jobs/stageRB/RBx_TC2to3_misaligned_seed42.sh
qsub rerun_exp/jobs/stageRB/RBx_TC2to3_misaligned_seed43.sh
qsub rerun_exp/jobs/stageRB/RBx_TC2to3_misaligned_seed44.sh

# ---- OR: one job that runs the whole chunk sequentially -------------
# (same runs, same output folders -- just fewer queue slots)
# qsub rerun_exp/jobs/stageRB/master_job_RBx.sh
