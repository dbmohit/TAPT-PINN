#!/bin/sh
# Stage A -- run FIRST; everything depends on these checkpoints.
# Submit from the repo root.  cd $(dirname $0)/.. first if needed.

qsub jobs/stageA/A_PT-TC1_seed42.sh
qsub jobs/stageA/A_PT-TC1_seed43.sh
qsub jobs/stageA/A_PT-TC1_seed44.sh
qsub jobs/stageA/A_PT-TC2_seed42.sh
qsub jobs/stageA/A_PT-TC2_seed43.sh
qsub jobs/stageA/A_PT-TC2_seed44.sh
qsub jobs/stageA/A_PT-TC3_seed42.sh
qsub jobs/stageA/A_PT-TC3_seed43.sh
qsub jobs/stageA/A_PT-TC3_seed44.sh
