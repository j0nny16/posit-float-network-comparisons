#!/usr/bin/env bash
# queue.sh: runs many commands, several at a time, on a computer that may be taken away at any moment
#
#   tools/queue.sh <file> [<file> ...]     one command per line, run in the folder of this project. Empty lines and # are skipped
#
# "@8 command" gives this one 8 cores, "@8+card command" also the graphics card: one of these runs at a time, the others go on
# meanwhile on the free cores, and cannot see the card. Every command has its cores for itself, and starts as soon as enough are free, in the
# order of the files. The commands have to skip what is complete, save their state and return 75 when SIGTERM stops them, as
# build/coordinates does; tools/once.sh makes that of any other program. Then the same call goes on after any interruption, also
# on another computer that got the results folder of the first one. From the environment:
#   THREADS=n      cores of a command without @, passed on as POSIT_THREADS and OMP_NUM_THREADS     default 4
#   CORES=n        cores for all together                                                          default: all that are allowed
#   RESULTS=dir    where the commands write, and this script queue.log and output.log               default results/queue
#   SYNC=command   copies the results away: at the start of a wait, every SYNC_EVERY seconds (300), and at the end.
#                  $RESULTS is known to it. Example: 'aws s3 sync "$RESULTS" s3://<bucket>/<folder>'
#   SPOT=1         asks EC2 every 5 seconds whether this spot instance is about to be taken away, and then stops and copies
#   GRACE=n        seconds that the commands have to stop, then they are killed                     default 60
#   SHUTDOWN=1     turns the computer off at the end, also after failures. Not if the last copy failed
#
# Returns 0 when everything is complete, 75 when it was stopped, 1 when a command failed (see queue.log) or was not copied
set -u
[ $# -gt 0 ] || { sed -n '2,22p' "$0"; exit 2; }
lines=()
for file in "$@"; do
	[ -r "$file" ] || { echo "cannot read $file" >&2; exit 2; }
	while IFS= read -r line || [ -n "$line" ]; do [[ $line =~ ^[[:space:]]*(#|$) ]] || lines+=("$line"); done < "$file"
done
here=$(dirname "$(readlink -f "$0")")
RESULTS=$(readlink -m "${RESULTS:-$here/../results/queue}"); export RESULTS
cd "$here/.." || exit 2
mkdir -p "$RESULTS"; log=$RESULTS/queue.log
free=()                                                  # the numbers of the cores that nobody uses
IFS=, read -ra ranges <<< "$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status)"
for range in "${ranges[@]}"; do for ((core = ${range%-*}; core <= ${range#*-}; core++)); do free+=("$core"); done; done
free=("${free[@]:0:${CORES:-${#free[@]}}}")
cores=${#free[@]}
say() { echo "$(date '+%F %T') $*" | tee -a "$log"; }
copy() {
	[ -n "${SYNC:-}" ] || return 0
	for _ in 1 2 3; do bash -c "$SYNC" > /dev/null 2>> "$log" && return 0; sleep 2; done
	say "could not copy the results"; return 1
}
taken_away() {
	[ "${SPOT:-0}" = 1 ] || return 1
	local at=${METADATA:-http://169.254.169.254}/latest token
	token=$(curl -sf -m 2 -X PUT "$at/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60") || return 1
	curl -sf -m 2 -o /dev/null -H "X-aws-ec2-metadata-token: $token" "$at/meta-data/spot/instance-action"
}
stopping=0 failed=0 ended=0 stopped_at=0 card=""             # card: the process that has the graphics card
declare -A running=() uses=() since=()
stop() {
	[ $stopping = 1 ] && return
	stopping=1 stopped_at=$SECONDS; say "stopping: $1"
	[ ${#running[@]} = 0 ] || kill -TERM "${!running[@]}" 2> /dev/null
}
trap 'stop "asked to"' TERM INT
collect() {                                              # those that have ended
	local id result
	for id in "${!running[@]}"; do
		kill -0 "$id" 2> /dev/null && continue
		wait "$id"; result=$?
		if [ $result = 0 ]; then ended=$((ended + 1)); say "done $ended of ${#lines[@]}, $((SECONDS - since[$id])) s: ${running[$id]}"
		elif [ $stopping = 1 ]; then :
		elif [ $result = 75 ]; then stop "a command was stopped by something else"
		else ended=$((ended + 1)) failed=$((failed + 1)); say "failed ($result): ${running[$id]}"; fi
		mapfile -t free < <(printf '%s\n' "${free[@]}" ${uses[$id]//,/ } | grep . | sort -n)
		[ "$card" != "$id" ] || card=""
		unset "running[$id]" "uses[$id]" "since[$id]"
	done
}
copied=$SECONDS asked=$SECONDS
look() {
	local id
	collect
	if [ $((SECONDS - asked)) -ge 5 ]; then asked=$SECONDS; taken_away && stop "this spot instance will be taken away"; fi
	if [ $stopping = 1 ]; then
		[ $((SECONDS - stopped_at)) -ge "${GRACE:-60}" ] || return 0
		for id in "${!running[@]}"; do say "killed: ${running[$id]}"; kill -KILL -- "-$id" 2> /dev/null; done
		sleep 0.5
	elif [ $((SECONDS - copied)) -ge "${SYNC_EVERY:-300}" ]; then copy; copied=$SECONDS; fi
}
say "start: ${#lines[@]} commands on $cores cores"
pattern='^[[:space:]]*@([0-9]+)(\+card)?[[:space:]]+(.*)$'
with_card=() without=()
for line in "${lines[@]}"; do
	if [[ $line =~ $pattern ]] && [ -n "${BASH_REMATCH[2]}" ]; then with_card+=("$line"); else without+=("$line"); fi
done
while [ $((${#with_card[@]} + ${#without[@]})) -gt 0 ]; do
	# those for the card come first, whenever it is free
	if [ ${#with_card[@]} -gt 0 ] && { [ -z "$card" ] || [ ${#without[@]} = 0 ]; }; then line=${with_card[0]} wants=1; else line=${without[0]} wants=0; fi
	need=${THREADS:-4} command=$line
	if [[ $line =~ $pattern ]]; then need=${BASH_REMATCH[1]} command=${BASH_REMATCH[3]}; fi
	[ "$need" -ge 1 ] || need=1
	[ "$need" -le "$cores" ] || need=$cores
	while look; { [ ${#free[@]} -lt "$need" ] || [ $wants = 1 -a -n "$card" ]; } && [ $stopping = 0 ]; do sleep 0.2; done
	[ $stopping = 1 ] && break
	if [ $wants = 1 ]; then with_card=("${with_card[@]:1}") see=(POSIT_USE="${POSIT_USE:-auto}" FLOAT_USE="${FLOAT_USE:-auto}")
	else without=("${without[@]:1}") see=(POSIT_USE=cpu FLOAT_USE=cpu CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1); fi
	mine=$(IFS=,; echo "${free[*]:0:$need}")
	free=("${free[@]:$need}")
	# a group of its own: Ctrl+C reaches only this script, which tells the others, and a kill leaves nothing behind
	env "${see[@]}" POSIT_THREADS="$need" OMP_NUM_THREADS="$need" setsid taskset -c "$mine" bash -c "exec env $command" >> "$RESULTS/output.log" 2>&1 < /dev/null &
	running[$!]=$line uses[$!]=$mine since[$!]=$SECONDS
	[ $wants = 0 ] || card=$!
done
while [ ${#running[@]} -gt 0 ]; do look; [ ${#running[@]} -gt 0 ] && sleep 0.2; done
result=0
[ $failed = 0 ] || result=1
[ $stopping = 0 ] || result=75
say "end: $([ $stopping = 1 ] && echo stopped || echo complete), $ended of ${#lines[@]} ended, $failed failed"
copy || { [ $result = 0 ] && result=1; exit $result; }
[ "${SHUTDOWN:-0}" = 1 ] && [ $stopping = 0 ] && sudo shutdown -h now
exit $result
