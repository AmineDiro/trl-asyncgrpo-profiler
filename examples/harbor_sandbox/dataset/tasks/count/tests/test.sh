#!/bin/bash
# Partial credit: the reward in [0, 1] goes to /logs/verifier/reward.txt.
mkdir -p /logs/verifier
r=0
if [ -f /app/count.txt ]; then r=0.4; [ "$(tr -d "[:space:]" < /app/count.txt)" = "$(wc -l < /etc/passwd)" ] && r=1; fi
echo $r > /logs/verifier/reward.txt
