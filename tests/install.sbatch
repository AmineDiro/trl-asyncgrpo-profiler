#!/bin/bash
# The README's laptop install line, from a clean environment: uvx from the GitHub repo, no ML stack.
# Site settings come from the environment, nothing here is tied to one cluster. Submit from the repository root, after
# `mkdir -p tests/logs`, with your partition on the command line: sbatch -p <cpu partition> tests/install.sbatch ...
#   AGPROF_VENV         a Python environment with numpy (and the training stack, where the script says so)
#   AGPROF_CHROMIUM_ENV optional: a script printing the `export LD_LIBRARY_PATH=...` lines headless Chromium needs on
#                       nodes without its system libraries
#SBATCH --job-name=agprof-install
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
L=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
URL=git+https://github.com/AmineDiro/trl-asyncgrpo-profiler
T=$(mktemp -d /tmp/agprof-install.XXXXXX); export UV_CACHE_DIR=$T/uv-cache UV_TOOL_DIR=$T/uv-tools HOME_BAK=$HOME
echo "repo page, unauthenticated: HTTP $(curl -s -o /dev/null -w "%{http_code}" https://github.com/AmineDiro/trl-asyncgrpo-profiler)"
echo "remote main: $(GIT_TERMINAL_PROMPT=0 git ls-remote https://github.com/AmineDiro/trl-asyncgrpo-profiler main | cut -c1-12); local main: $(git -C $L rev-parse HEAD | cut -c1-12)"
GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null uvx -q --from $URL agprof | head -n 4; echo "agprof rc=${PIPESTATUS[0]}"
GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null uvx -q --from $URL agprof ls $L/runs; echo "ls rc=$?"
GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null uvx -q --from $URL agprof check $L/runs/r1d-4gpu-lib2.agprof | head -n 3; echo "check rc=${PIPESTATUS[0]}"
GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null uvx -q --from $URL python -c "import importlib.util as u; print({m: bool(u.find_spec(m)) for m in ['torch','numpy','trl','huggingface_hub']})"
find $T -mindepth 1 -delete 2>/dev/null; rmdir $T 2>/dev/null
