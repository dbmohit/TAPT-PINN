#!/bin/sh
# Stage B -- run AFTER Stage A (needs A_PT-TC1_seed42).
# Submit from the repo root.  cd $(dirname $0)/.. first if needed.

qsub jobs/stageB/B_TC1to2_strat1_seed42.sh
qsub jobs/stageB/B_TC1to2_strat1_seed43.sh
qsub jobs/stageB/B_TC1to2_strat1_seed44.sh
qsub jobs/stageB/B_TC1to2_strat2_seed42.sh
qsub jobs/stageB/B_TC1to2_strat2_seed43.sh
qsub jobs/stageB/B_TC1to2_strat2_seed44.sh
qsub jobs/stageB/B_TC1to2_strat3_seed42.sh
qsub jobs/stageB/B_TC1to2_strat3_seed43.sh
qsub jobs/stageB/B_TC1to2_strat3_seed44.sh
qsub jobs/stageB/B_TC1to2_stratunified_seed42.sh
qsub jobs/stageB/B_TC1to2_stratunified_seed43.sh
qsub jobs/stageB/B_TC1to2_stratunified_seed44.sh
qsub jobs/stageB/B_TC1to3_strat1_seed42.sh
qsub jobs/stageB/B_TC1to3_strat1_seed43.sh
qsub jobs/stageB/B_TC1to3_strat1_seed44.sh
qsub jobs/stageB/B_TC1to3_strat2_seed42.sh
qsub jobs/stageB/B_TC1to3_strat2_seed43.sh
qsub jobs/stageB/B_TC1to3_strat2_seed44.sh
qsub jobs/stageB/B_TC1to3_strat3_seed42.sh
qsub jobs/stageB/B_TC1to3_strat3_seed43.sh
qsub jobs/stageB/B_TC1to3_strat3_seed44.sh
qsub jobs/stageB/B_TC1to3_stratunified_seed42.sh
qsub jobs/stageB/B_TC1to3_stratunified_seed43.sh
qsub jobs/stageB/B_TC1to3_stratunified_seed44.sh
