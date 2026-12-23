#!/bin/sh
# Stage RB -- transfer ablations (strategy 2). Run AFTER Stage RA and Stage A.
# Submit from the REPO ROOT (the jobs do `cd $PBS_O_WORKDIR` and use
# ./results/runs/... and rerun_exp/py_script/... relative to it).

# Depends on: A_PT-TC1_seed42 / A_PT-TC2_seed42 (existing) for the full and noPC arms,
#             RA_PT-TC{1,2}_{noSplit,none}_seed42 for the K=1 arms.
# 36 jobs: {TC1->2, TC1->3, TC2->3} x {full, noPC, noSplit, none} x 3 seeds.
# The 9 `full` jobs duplicate the existing B_TC1to2_strat2_*, B_TC1to3_strat2_*
# and C_TC2to3_fromPT_strat2_* runs -- drop those 9 lines if you would rather reuse them
# (compile_results.py falls back to the legacy runs automatically).

qsub rerun_exp/jobs/stageRB/RB_TC1to2_full_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_full_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_full_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noPC_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noPC_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noPC_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_none_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_none_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to2_none_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_full_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_full_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_full_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noPC_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noPC_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noPC_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_none_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_none_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC1to3_none_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_full_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_full_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_full_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noPC_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noPC_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noPC_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noSplit_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noSplit_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_noSplit_seed44.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_none_seed42.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_none_seed43.sh
qsub rerun_exp/jobs/stageRB/RB_TC2to3_none_seed44.sh

# ---- OR: one job that runs the whole chunk sequentially -------------
# (same runs, same output folders -- just fewer queue slots)
# qsub rerun_exp/jobs/stageRB/master_job_RB_K4.sh
# qsub rerun_exp/jobs/stageRB/master_job_RB_K1_TC1to2.sh
# qsub rerun_exp/jobs/stageRB/master_job_RB_K1_TC1to3.sh
# qsub rerun_exp/jobs/stageRB/master_job_RB_K1_TC2to3.sh
