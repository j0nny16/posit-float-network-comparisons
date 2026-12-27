#!/usr/bin/env bash
# once.sh: makes any program fit for tools/queue.sh: it runs once, and never again when it was successful
#
#   tools/once.sh <file> <command> [<argument> ...]
#
# What the command prints goes to <file>.part, and is <file> when it succeeded. If the file is there, nothing happens. A
# command that was stopped or has failed begins anew the next time, so it should not take many hours, or save its state itself.
# What a failed one printed is in <file>.failed. Returns what the command returned, or 75 after SIGTERM
set -u
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 2; }
file=$1; shift
[ -e "$file" ] && exit 0
mkdir -p "$(dirname "$file")"
[ -e "$file.failed" ] && mv -f "$file.failed" "$file.part"
stopped=0 child="" result=0
trap 'stopped=1; [ -z "$child" ] || kill -TERM "$child" 2> /dev/null' TERM INT
"$@" > "$file.part" 2>&1 &
child=$!
[ $stopped = 0 ] || kill -TERM "$child" 2> /dev/null
# a signal ends "wait" early, so it is asked again until the command has really ended
while wait "$child"; result=$?; kill -0 "$child" 2> /dev/null; do :; done
[ $stopped = 0 ] || result=75
case $result in
	0) sync "$file.part"; mv "$file.part" "$file" ;;
	75) ;;
	*) mv "$file.part" "$file.failed" ;;
esac
exit $result
