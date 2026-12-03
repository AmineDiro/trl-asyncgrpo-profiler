#!/bin/sh
# agprof in-box poller and reader. POSIX sh (dash, bash, busybox ash); the files live next to this script.
#   sh rec.sh run [cg]                       every 0.5 s: walk /proc (own uid only, all when root), append to proc.log;
#     its own row counts the CPU of the cat and sleep it runs each tick
#       c <up> <epoch> <up>                                            once: the box clock between two uptime reads
#       n <up> <pid> <ppid> <starttime> <comm>                         first seen at tick <up>
#       r <up> <pid> <starttime> <comm>                                  its name changed (an exec, Node's process.title)
#       x <up> <pid> <starttime> <last up> <utime> <stime> <max rss>   gone by <up> (the end of a tick's walk), last seen at <last up>
#       g <up> <usage_usec> <throttled_usec> <nr_throttled> <mem.current> <mem.peak> <oom_kill>   1 Hz, cg=1 only
#       t <up> <up after>                                              end of each tick: a process not listed by now is gone
#     and rewrites `live` (l <pid> <starttime> <last up> <utime> <stime> <max rss>) for the processes still running.
#     Times are /proc/uptime seconds, CPU in clock ticks, RSS in pages. Stops after a tick that began with `stop` present
#     (or when the directory goes), then creates `done`.
#   sh rec.sh pull <cmd.log off> <py.log off> <proc.log off> <max bytes> [final]
#     prints `== clock <up> <epoch> <up>`, `== rec <pid> <alive>`, then per file `== <name> <off> <n>` followed by
#     exactly <n> bytes from <off> and a newline; `final` first stops the poller and waits (up to 1.5 s) for its last
#     tick, then also prints `== live 0 <n>` + the live file.
D=${0%/*}
[ "$D" = "$0" ] && D=.
case $1 in
run)
  cg=${2:-0}
  me=$$
  printf '%s\n' "$me" > "$D/rec.pid"
  uid=
  while read -r k v _; do [ "$k" = Uid: ] && uid=$v && break; done < /proc/self/status
  read -r st < /proc/self/stat
  set -- $st
  nf=$#
  nl='
'
  sp=' 	
'
  read -r u1 _ < /proc/uptime
  ep=$(date +%s.%N 2>/dev/null)
  read -r u2 _ < /proc/uptime
  case $ep in
  *[!0-9.]* | *. | '')  # busybox (prints %N as is, or as nothing): whole seconds only, so find the moment the second turns (within ~30 ms)
    u1=$u2 s0=$(date +%s) s1=$s0 ep= i=0
    while [ $i -lt 60 ]; do
      sleep 0.02
      read -r ub _ < /proc/uptime
      s1=$(date +%s)
      read -r u2 _ < /proc/uptime
      [ "$s1" != "$s0" ] && ep=$s1.000000 && break
      u1=$ub i=$((i + 1))
    done
    [ -n "$ep" ] || ep=$s1  # the second never turned: whole seconds, which the reader widens by one
    ;;
  esac
  printf 'c %s %s %s\n' "$u1" "$ep" "$u2" >> "$D/proc.log"
  prev=
  tick=0
  while [ -d "$D" ]; do
    last=
    [ -e "$D/stop" ] && last=1  # a tick begun after `stop` lists nothing that ended before the final pull
    read -r up _ < /proc/uptime
    cur=
    live=
    files=
    for d in /proc/[0-9]*; do
      [ "$uid" = 0 ] || [ -O "$d" ] && files="$files $d/stat"
    done
    # one cat for all stat files: read(1) in dash and busybox takes one syscall per byte, $(...) reads in blocks
    all=
    [ -n "$files" ] && all=$(cat $files 2>/dev/null)
    set -f
    IFS=$nl
    for st in $all; do
      IFS=$sp
      set -- $st
      case $# in "$nf") case $2 in *")") ;; *) set -- ;; esac ;; *) set -- ;; esac
      if [ $# = 0 ]; then  # a comm with spaces: split after its last ") "
        rest=${st##*) }
        [ "$rest" = "$st" ] && continue
        set -- "${st%% *}" c $rest
        [ $# = "$nf" ] || continue
      fi
      pid=$1
      case $pid in '' | *[!0-9]*) continue ;; esac
      [ "$4" = "$me" ] && continue
      u=${14} s=${15}
      [ "$pid" = "$me" ] && u=$((${14} + ${16})) s=$((${15} + ${17}))  # the poller's own row: with its cat and sleep
      eval "o=\${P_$pid-} oc=\${C_$pid-}"
      comm=${st#*(}; comm=${comm%) *}
      case $comm in ''|*[!A-Za-z0-9._+-]*) comm='?' ;; esac
      if [ "${o%% *}" != "${22}" ]; then
        [ -n "$o" ] && printf 'x %s %s %s\n' "$up" "$pid" "$o" >> "$D/proc.log"
        printf 'n %s %s %s %s %s\n' "$up" "$pid" "$4" "${22}" "$comm" >> "$D/proc.log"
        mx=${24}
      else
        [ "$comm" != "$oc" ] && printf 'r %s %s %s %s\n' "$up" "$pid" "${22}" "$comm" >> "$D/proc.log"
        mx=${o##* }
        [ "${24}" -gt "$mx" ] && mx=${24}
      fi
      eval "C_$pid=\$comm"
      o="${22} $up $u $s $mx"
      eval "P_$pid=\$o"
      cur="$cur $pid"
      live="${live}l $pid $o
"
    done
    IFS=$sp
    set +f
    read -r ue _ < /proc/uptime  # the walk is over: what it did not list was gone by now
    for pid in $prev; do
      case "$cur " in *" $pid "*) continue ;; esac
      eval "printf 'x %s %s %s\n' \"\$ue\" $pid \"\$P_$pid\"" >> "$D/proc.log"
      unset "P_$pid" "C_$pid"
    done
    prev=$cur
    printf '%s' "$live" > "$D/live"
    printf 't %s %s\n' "$up" "$ue" >> "$D/proc.log"
    if [ "$cg" = 1 ] && [ $((tick % 2)) = 0 ]; then
      u=- t=- n=- m=- p=- o=-
      while read -r k v; do
        case $k in usage_usec) u=$v ;; throttled_usec) t=$v ;; nr_throttled) n=$v ;; esac
      done < /sys/fs/cgroup/cpu.stat
      read -r m < /sys/fs/cgroup/memory.current
      [ -r /sys/fs/cgroup/memory.peak ] && read -r p < /sys/fs/cgroup/memory.peak
      while read -r k v; do [ "$k" = oom_kill ] && o=$v; done < /sys/fs/cgroup/memory.events
      printf 'g %s %s %s %s %s %s %s\n' "$up" "$u" "$t" "$n" "$m" "$p" "$o" >> "$D/proc.log"
    fi
    tick=$((tick + 1))
    [ -n "$last" ] && break
    [ -e "$D/stop" ] || sleep 0.5
  done 2>/dev/null
  : > "$D/done" 2>/dev/null
  ;;
pull)
  shift
  read -r u1 _ < /proc/uptime
  ep=$(date +%s.%N 2>/dev/null)
  case $ep in *[!0-9.]* | *. | '') ep=$(date +%s) ;; esac
  read -r u2 _ < /proc/uptime
  printf '== clock %s %s %s\n' "$u1" "$ep" "$u2"
  rp=
  read -r rp 2>/dev/null < "$D/rec.pid"
  a=0
  [ -n "$rp" ] && [ -d "/proc/$rp" ] && a=1
  printf '== rec %s %s\n' "${rp:--}" "$a"
  max=$4
  final=${5-}
  if [ "$final" = final ]; then  # the poller's last tick first, so its last lines and `live` agree
    : > "$D/stop"
    i=0
    while [ "$a" = 1 ] && [ ! -e "$D/done" ] && [ $i -lt 30 ]; do sleep 0.05; i=$((i + 1)); done
  fi
  for f in cmd.log py.log proc.log; do
    o=$1
    shift
    sz=$(wc -c 2>/dev/null < "$D/$f")
    sz=$((${sz:-0} + 0))
    [ "$o" -gt "$sz" ] && o=0
    n=$((sz - o))
    [ "$n" -gt "$max" ] && n=$max
    printf '== %s %s %s\n' "$f" "$o" "$n"
    [ "$n" -gt 0 ] && tail -c +$((o + 1)) "$D/$f" | head -c "$n"
    printf '\n'
  done
  if [ "$final" = final ]; then
    sz=$(wc -c 2>/dev/null < "$D/live")
    sz=$((${sz:-0} + 0))
    printf '== live 0 %s\n' "$sz"
    [ "$sz" -gt 0 ] && head -c "$sz" "$D/live"
    printf '\n'
  fi
  printf '== end\n'
  ;;
esac
