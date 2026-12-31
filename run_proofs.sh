#!/bin/bash
# Runs the computer-assisted proofs of the paper and writes their logs to the folder logs.
# Usage:  bash run_proofs.sh        the first table of proofs and the second proofs (about half an hour on one core)
#         bash run_proofs.sh all    in addition the second table of proofs (about three hours more)
set -e
cd "$(dirname "$0")"
bash cap/run_all_proofs.sh
bash kam/run_all.sh
(cd audit && KAM=../kam python3 a39_proofs2.py > ../logs/a39_proofs2.log)
bash proofs2/run_all.sh
if [ "$1" = all ]; then bash global/run_all.sh; fi
echo "all proofs passed"
