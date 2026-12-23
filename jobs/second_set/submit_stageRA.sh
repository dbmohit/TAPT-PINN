#!/bin/sh
# Stage RA -- pretrain ablations. Run FIRST: the K=1 arms of Stage RB need these.
# Submit from the REPO ROOT (the jobs do `cd $PBS_O_WORKDIR` and use
# ./results/runs/... and rerun_exp/py_script/... relative to it).

# Depends on: nothing (trains from scratch).
# The `full` pretrain arm is NOT here -- it already exists as results/runs/A_PT-TC*_seed*.
# 27 jobs: TC{1,2,3} x {noPC, noSplit, none} x seeds {42,43,44}.
# K=1 jobs (noSplit/none) ask for 03:00:00 -- they do ~3.3x more gradient steps per epoch than K=4 at the same epoch budget.

qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noPC_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noPC_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noPC_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_none_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_none_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC1_none_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noPC_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noPC_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noPC_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_none_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_none_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC2_none_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noPC_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noPC_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noPC_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_none_seed42.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_none_seed43.sh
qsub rerun_exp/jobs/stageRA/RA_PT-TC3_none_seed44.sh

# ---- OR: one job that runs the whole chunk sequentially -------------
# (same runs, same output folders -- just fewer queue slots)
# qsub rerun_exp/jobs/stageRA/master_job_RA_noPC.sh
# qsub rerun_exp/jobs/stageRA/master_job_RA_K1_TC1.sh
# qsub rerun_exp/jobs/stageRA/master_job_RA_K1_TC2.sh
# qsub rerun_exp/jobs/stageRA/master_job_RA_K1_TC3.sh
