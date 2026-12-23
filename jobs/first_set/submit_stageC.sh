#!/bin/sh
# Stage C -- run AFTER Stage B (chainB needs B_TC1to2_*_seed42) and Stage A (fromPT needs A_PT-TC2_seed42).
# Submit from the repo root.  cd $(dirname $0)/.. first if needed.

qsub jobs/stageC/C_TC2to3_chainB_strat1_seed42.sh
qsub jobs/stageC/C_TC2to3_chainB_strat1_seed43.sh
qsub jobs/stageC/C_TC2to3_chainB_strat1_seed44.sh
qsub jobs/stageC/C_TC2to3_chainB_strat2_seed42.sh
qsub jobs/stageC/C_TC2to3_chainB_strat2_seed43.sh
qsub jobs/stageC/C_TC2to3_chainB_strat2_seed44.sh
qsub jobs/stageC/C_TC2to3_chainB_strat3_seed42.sh
qsub jobs/stageC/C_TC2to3_chainB_strat3_seed43.sh
qsub jobs/stageC/C_TC2to3_chainB_strat3_seed44.sh
qsub jobs/stageC/C_TC2to3_chainB_stratunified_seed42.sh
qsub jobs/stageC/C_TC2to3_chainB_stratunified_seed43.sh
qsub jobs/stageC/C_TC2to3_chainB_stratunified_seed44.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat1_seed42.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat1_seed43.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat1_seed44.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat2_seed42.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat2_seed43.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat2_seed44.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat3_seed42.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat3_seed43.sh
qsub jobs/stageC/C_TC2to3_fromPT_strat3_seed44.sh
qsub jobs/stageC/C_TC2to3_fromPT_stratunified_seed42.sh
qsub jobs/stageC/C_TC2to3_fromPT_stratunified_seed43.sh
qsub jobs/stageC/C_TC2to3_fromPT_stratunified_seed44.sh
