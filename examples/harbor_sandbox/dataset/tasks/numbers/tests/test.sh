#!/bin/bash
# Partial credit: the reward in [0, 1] goes to /logs/verifier/reward.txt.
mkdir -p /logs/verifier
r=0
if [ -f /app/numbers.txt ]; then r=0.2; [ "$(cat /app/numbers.txt)" = "$(seq 1 5)" ] && r=1; fi
echo $r > /logs/verifier/reward.txt
