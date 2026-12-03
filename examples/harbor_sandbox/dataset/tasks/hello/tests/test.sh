#!/bin/bash
# Partial credit: the reward in [0, 1] goes to /logs/verifier/reward.txt.
mkdir -p /logs/verifier
r=0
if [ -f /app/hello.txt ]; then r=0.5; [ "$(cat /app/hello.txt)" = "hello world" ] && r=1; fi
echo $r > /logs/verifier/reward.txt
