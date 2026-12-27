#!/usr/bin/env bash
# queue.sh: runs many commands, several at a time, on a computer that may be taken away at any moment
#
#   tools/queue.sh <file>        one command per line, run in the folder of this project. Empty lines and # are skipped
#
# The commands have to be programs that skip what is complete, save their state, and return 75 when they were stopped by
# SIGTERM, like build/coordinates. Then the same call goes on after any interruption, also on another computer that got the
# results folder of the first one. From the environment:
#   JOBS=n         commands at a time                                     default 1
#   THREADS=n      threads of each, passed on as POSIT_THREADS            default: all, shared by the jobs
#   RESULTS=dir    where the commands write, and this script its log      default results/coordinates
#   SYNC=command   copies the results away: at the start of a wait, every SYNC_EVERY seconds (300), and at the end.
#                  $RESULTS is known to it. Example: 'aws s3 sync --delete "$RESULTS" s3://<bucket>/<folder>'
#   SPOT=1         asks EC2 every 5 seconds whether this spot instance is about to be taken away, and then stops and copies
#   SHUTDOWN=1     turns the computer off at the end, also after failures. Not if the last copy failed
#
# Returns 0 when everything is complete, 75 when it was stopped, 1 when a command failed (see queue.log) or was not copied
set -u
[ -r "${1:-}" ] || { sed -n '2,20p' "$0"; exit 2; }
jobs_file=$(readlink -f "$1")
cd "$(dirname "$(readlink -f "$0")")/.." || exit 2
JOBS=${JOBS:-1}; export POSIT_THREADS=${THREADS:-$(( ($(nproc) + JOBS - 1) / JOBS ))} OMP_NUM_THREADS=1
export RESULTS=${RESULTS:-$PWD/results/coordinates}; mkdir -p "$RESULTS"; log=$RESULTS/queue.log
say() { echo "$(date '+%F %T') $*" | tee -a "$log"; }
copy() {
	[ -n "${SYNC:-}" ] || return 0
	for _ in 1 2 3; do bash -c "$SYNC" > /dev/null 2>> "$log" && return 0; sleep 2; done
	say "could not copy the results"; return 1
}
taken_away() {
	[ "${SPOT:-0}" = 1 ] || return 1
	local at=http://169.254.169.254/latest token
	token=$(curl -sf -m 2 -X PUT "$at/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60") || return 1
	curl -sf -m 2 -o /dev/null -H "X-aws-ec2-metadata-token: $token" "$at/meta-data/spot/instance-action"
}
stopping=0 failed=0
declare -A running=()
stop() { [ $stopping = 1 ] && return; stopping=1; say "stopping: $1"; [ ${#running[@]} = 0 ] || kill -TERM "${!running[@]}" 2>> /dev/null; }
trap 'stop "asked to"' TERM INT
collect() {                                              # those that have ended
	local id result
	for id in "${!running[@]}"; do
		kill -0 "$id" 2> /dev/null && continue
		wait "$id"; result=$?
		if [ $result = 75 ]; then [ $stopping = 1 ] || stop "a command was stopped by something else"
		elif [ $result != 0 ]; then failed=$((failed + 1)); say "failed ($result): ${running[$id]}"; fi
		unset "running[$id]"
	done
}
copied=$SECONDS asked=$SECONDS
look() {
	collect
	if [ $((SECONDS - asked)) -ge 5 ]; then asked=$SECONDS; taken_away && stop "this spot instance will be taken away"; fi
	if [ $((SECONDS - copied)) -ge "${SYNC_EVERY:-300}" ]; then copy; copied=$SECONDS; fi
}
say "start: $(grep -cvE '^\s*(#|$)' "$jobs_file") commands, $JOBS at a time with $POSIT_THREADS threads"
while IFS= read -r line <&3 || [ -n "$line" ]; do
	[[ $line =~ ^[[:space:]]*(#|$) ]] && continue
	while [ ${#running[@]} -ge "$JOBS" ]; do look; [ ${#running[@]} -ge "$JOBS" ] && sleep 0.2; done
	[ $stopping = 1 ] && break
	bash -c "exec $line" >> "$log" 2>&1 3<&- &
	running[$!]=$line
done 3< "$jobs_file"
while [ ${#running[@]} -gt 0 ]; do look; [ ${#running[@]} -gt 0 ] && sleep 0.2; done
result=0
[ $failed = 0 ] || result=1
[ $stopping = 0 ] || result=75
say "end: $([ $stopping = 1 ] && echo stopped || echo complete), $failed failed"
copy || { [ $result = 0 ] && result=1; exit $result; }
[ "${SHUTDOWN:-0}" = 1 ] && [ $stopping = 0 ] && sudo shutdown -h now
exit $result
