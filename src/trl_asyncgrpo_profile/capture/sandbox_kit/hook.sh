# agprof: sourced through BASH_ENV by every non-interactive bash of the agent run. One `s` line when bash starts,
# one `e` line from the EXIT trap: rc, then utime stime cutime cstime in clock ticks from /proc/$$/stat (one write, so
# lines of concurrent shells never interleave). No fork, nothing on stdout or stderr, the exit status is untouched.
# Needs bash >= 4.0 (`${v:0:n}`, `[[`, `builtin`); bash < 5.0 has no EPOCHREALTIME and stamps `u<uptime>` instead.
if [[ -z ${__AGPROF_H-} ]]; then
  __AGPROF_H=1
  __agprof_f=${BASH_SOURCE[0]%/*}/cmd.log
  if [[ -n ${BASH_EXECUTION_STRING+x} ]]; then
    __agprof_w=${BASH_EXECUTION_STRING#"${BASH_EXECUTION_STRING%%[![:space:]]*}"}; __agprof_w=${__agprof_w%%[[:space:];|&]*}
  else
    __agprof_w=$0
  fi
  __agprof_w=${__agprof_w##*/}; __agprof_w=${__agprof_w:0:32}
  [[ $__agprof_w == *[!A-Za-z0-9._+-]* || -z $__agprof_w ]] && __agprof_w='?'
  if [[ -n ${EPOCHREALTIME-} ]]; then __agprof_t=$EPOCHREALTIME; else __agprof_t=; builtin read -r __agprof_t _ 2>/dev/null </proc/uptime || :; __agprof_t=u$__agprof_t; fi
  { builtin printf 's %s %s %s %s\n' "$$" "$PPID" "$__agprof_t" "$__agprof_w"
    if [[ ${AGPROF_SANDBOX_ARGS-} == 1 ]]; then __agprof_a=${BASH_EXECUTION_STRING-}; __agprof_a=${__agprof_a:0:120}; builtin printf 'a %s %s\n' "$$" "${__agprof_a//[^ -~]/ }"; fi
  } 2>/dev/null >>"$__agprof_f" || :
  trap '__agprof_rc=$?
if [[ -n ${EPOCHREALTIME-} ]]; then __agprof_t=$EPOCHREALTIME; else __agprof_t=; builtin read -r __agprof_t _ 2>/dev/null </proc/uptime || :; __agprof_t=u$__agprof_t; fi
__agprof_l=; builtin read -r __agprof_l 2>/dev/null </proc/$$/stat || :; IFS=" "; builtin set -f; builtin set -- ${__agprof_l##*) }
builtin printf "e %s %s %s %s %s %s %s\n" "$$" "$__agprof_t" "$__agprof_rc" "${12--}" "${13--}" "${14--}" "${15--}" 2>/dev/null >>"$__agprof_f" || :' EXIT
fi
