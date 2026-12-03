# agprof: sourced through BASH_ENV by every non-interactive bash of the agent run. One `s` line when bash starts (pid,
# ppid, time, first word, start time from /proc/$$/stat in clock ticks, `-` when unreadable), in one write so lines of
# concurrent shells never interleave. No trap: bash still execs the last command of `bash -c` exactly as it would have
# (same pid, same signal deaths, nothing left behind when it is killed), so the end of a command comes from the poller
# (rec.sh) and its exit code is not known. Forks nothing, writes nothing to the command's output, leaves no variable
# behind and puts `$_` and `$?` back as they were. When the image has its own BASH_ENV, the install puts in place of the
# last line an unset and that file, sourced last, so `$?` and PIPESTATUS are what that file left; `$_` is then the
# file's path (`.` sets it), not its last argument. Skipped when sourced again by hand (`. "$BASH_ENV"`: BASH_LINENO >
# 0). `$_` comes back as the last argument of the call to a function that unsets itself and the variables: bash 4.0-4.2
# do not unwind a sourced file left with `return` from inside `eval` (LINENO, BASH_LINENO and xtrace stay as the file
# left them). Tested on bash 4.0 to 5.3; bash < 5.0 has no EPOCHREALTIME and stamps `u<uptime>` instead.
{ if [[ ${BASH_LINENO[0]-0} == 0 ]]; then
  __agprof_u=$_
  if [[ -n ${BASH_EXECUTION_STRING+x} ]]; then
    __agprof_w=${BASH_EXECUTION_STRING#"${BASH_EXECUTION_STRING%%[![:space:]]*}"}; __agprof_w=${__agprof_w%%[[:space:];|&]*}
  else
    __agprof_w=$0
  fi
  __agprof_w=${__agprof_w##*/}; __agprof_w=${__agprof_w:0:32}
  [[ $__agprof_w == *[!A-Za-z0-9._+-]* || -z $__agprof_w ]] && __agprof_w='?'
  if [[ -n ${EPOCHREALTIME-} ]]; then __agprof_t=$EPOCHREALTIME; else __agprof_t=; builtin read -r __agprof_t _ </proc/uptime || :; __agprof_t=u$__agprof_t; fi
  __agprof_s=; builtin read -r __agprof_s </proc/$$/stat || :; __agprof_s=(${__agprof_s##*) })
  { builtin printf 's %s %s %s %s %s\n' "$$" "$PPID" "$__agprof_t" "$__agprof_w" "${__agprof_s[19]:--}"
    if [[ ${AGPROF_SANDBOX_ARGS-} == 1 ]]; then __agprof_t=${BASH_EXECUTION_STRING-}; __agprof_t=${__agprof_t:0:120}; builtin printf 'a %s %s\n' "$$" "${__agprof_t//[^ -~]/ }"; fi
  } >>"${BASH_SOURCE[0]%/*}/cmd.log" || :
fi; } 2>/dev/null
# agprof: the image's own BASH_ENV
{ if [[ ${BASH_LINENO[0]-0} == 0 ]]; then __agprof_f() { builtin unset -f __agprof_f; builtin unset -v __agprof_u __agprof_w __agprof_t __agprof_s; }; __agprof_f "$__agprof_u"; fi; } 2>/dev/null
