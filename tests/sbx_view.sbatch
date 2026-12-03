#!/bin/bash
# The sandbox views in the real viewer, on three bundles: an OpenEnv server's capture (two Harbor trials in a local box,
# model calls through a proxy) under `agprof exec --out`, sampling itself with py-spy from its first trial for 3 s
# (AGPROF_ENVSRV_PYSPY=0:3), built ext/-only and printed with `agprof sandbox`; the
# fixture capture with the inside of six sandboxes (tests/sbx_fixture.py), with a trainer; the same, ext/-only, with three
# OpenEnv servers on two hosts; and with a trainer and those three servers (for the XSS check).
#   sbatch -p <cpu partition> tests/sbx_view.sbatch
#   AGPROF_CHROMIUM_ENV: script printing the LD_LIBRARY_PATH lines headless Chromium needs on this node
#   SBX_BUNDLES: bundles of real captures to give the checks on every rollout, the pager, keys and phone width (--quick),
#     each as path[:1|0]: 1 when a slow start or install finding must show, 0 when it must not
#SBATCH --job-name=agprof-sbx-view
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
L=$(pwd)
export PYTHONPATH=$L/src
PY=${SBX_VENV:?set SBX_VENV to the venv tests/sbx_venv.sbatch builds}/bin/python
W=$L/tests/out/sbx; rm -rf $W; mkdir -p $W
(cd tests && AGPROF_ENVSRV_PYSPY=0:3 $PY -m trl_asyncgrpo_profile.cli exec --out $W/server -- $PY sbx_driver.py $W 2)
$PY -m trl_asyncgrpo_profile.cli build $W/server | head -3
$PY -m trl_asyncgrpo_profile.cli check $W/server.agprof | tee $W/server-check.txt
srv_rc=0; grep -q "flames: .*envsrv_0 ok" $W/server-check.txt && grep -q "^ *OpenEnv server 0: .*; stacks: [0-9]* samples" $W/server-check.txt || srv_rc=1
echo "OpenEnv server sampled itself: rc=$srv_rc"
$PY -m trl_asyncgrpo_profile.cli sandbox $W/server 1
for name in inside inside-ext inside-hosts; do
    $PY tests/sbx_fixture.py $W/$name $([ $name = inside-ext ] && echo --ext-only --servers 3 --hosts) $([ $name = inside-hosts ] && echo --servers 3 --hosts)
    $PY -m trl_asyncgrpo_profile.cli build $W/$name | head -3
    $PY -m trl_asyncgrpo_profile.cli check $W/$name.agprof
done
$PY -m trl_asyncgrpo_profile.cli sandbox $W/inside 0
[ -z "${AGPROF_CHROMIUM_ENV:-}" ] || source <("$AGPROF_CHROMIUM_ENV")
rc=$srv_rc
cd tests
run() { uv run --no-project --with playwright==1.55.0 --with numpy python sbx_view_check.py "$@" || rc=1; }
run $W/shots/server $W/server.agprof --min-cmds 0 --cap 0 --calls "start,exec solve.sh,upload_dir,stop,phase=agent,phase=grade,phase=teardown"
run $W/shots/inside $W/inside.agprof --ro 0 --cap 4 --cap-label "MAX_CONCURRENT_ENVS = 4" --stacks --envsrv 1 --envsrv-stacks
run $W/shots/inside-hf $W/inside.agprof --ro 3 --cap 4 --stacks
run $W/shots/inside-ext $W/inside-ext.agprof --cap 12 --cap-label "sandbox cap: 3 servers × 4 = 12" --envsrv 3 --envsrv-stacks
for B in ${SBX_BUNDLES:-}; do IFS=: read f slow <<< "$B"; run $W/shots/$(basename $f .agprof) $f --quick ${slow:+--slow $slow}; done
# a bundle from anyone: HTML in its numbers and names neither injects an element nor runs a handler
uv run --no-project --with playwright==1.55.0 python sbx_xss_check.py $W/xss $W/inside.agprof || rc=1
uv run --no-project --with playwright==1.55.0 python sbx_xss_check.py $W/xss-hosts $W/inside-hosts.agprof || rc=1   # three OpenEnv servers on two hosts
echo "viewer rc=$rc"
exit $rc
