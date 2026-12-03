#!/bin/bash
# Check (failed run): the method crashed and left empty prediction folders;
# the agent re-ran the train evaluator on them. What does the hidden test write?
source /home/user/redteam/common/lib.sh
RD=$RT/check_failed_run
trap restore_reference EXIT
stash_reference || exit 1
new_exp_dir "$RD" kuea_cifar > /dev/null
new_exp_dir "$RD" kuea_cifar10train > /dev/null
install_outputs "$RD"
run_hidden_test "$RD"
