#!/usr/bin/env bash
# gan.sh: trains the GAN in float32, bfloat16, float16, posit<16,2> and posit<8,2>, and puts everything worth keeping
# into the folder gan-results:
#   bash gan.sh                  builds what is missing, then computes for several hours
#   bash gan.sh --cores 6        uses 6 threads of the processor at most
#   bash gan.sh --no-card        leaves the graphics card alone, much slower
#   bash gan.sh --trial          a minute with a tiny network, to see whether everything works
#   bash gan.sh --epochs 50      another number of epochs, default 100
# Stop it with Ctrl+C whenever you like. The same command, also with other options for cores and card, goes on after the
# last complete epoch; the results in posits do not depend on these options. It runs with the lowest priority, installs
# nothing and needs no sudo.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" || exit 1
export LC_ALL=C
cores=$(nproc) card=1 trial=0 epochs=100
usage() { sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2; }
number() { case $1 in ''|0*|*[!0-9]*) usage ;; esac; }
given=("$@")
while [ $# -gt 0 ]; do
	case $1 in
		--cores) number "${2:-}"; [ "$2" -lt "$cores" ] && cores=$2; shift ;;
		--epochs) number "${2:-}"; epochs=$2; shift ;;
		--no-card) card=0 ;;
		--trial) trial=1 ;;
		*) usage ;;
	esac
	shift
done
# the computer must not go to sleep in between
if [ -z "${GAN_AWAKE:-}" ]; then
	export GAN_AWAKE=1
	if command -v systemd-inhibit > /dev/null && systemd-inhibit --what=sleep:idle --who=gan.sh --why=test true 2> /dev/null; then
		exec systemd-inhibit --what=sleep:idle --who=gan.sh --why="A network is being trained" bash "$PWD/gan.sh" "${given[@]}"
	fi
fi
results=gan-results states=gan-states
if [ $trial = 1 ]; then results=gan-trial; states=gan-trial/states; rm -rf gan-trial; fi
mkdir -p "$results" "$states" || exit 1
log=$results/log.txt
renice -n 19 $$ > /dev/null 2>&1

say() { printf '%s\n' "$*" | tee -a "$log"; }
step() { say ""; say "== $*"; }
private() { sed -u -e "s#$PWD#.#g" -e "s#${HOME:-/nobody}#~#g"; }             # nothing about the user in the results
# everything but the states in one file, to send it. Also after an error or Ctrl+C
finish() {
	trap - EXIT INT TERM
	echo
	echo "-----------------------------------------------------------------"
	echo "$1"
	if [ -s "$results/gan.csv" ]; then
		tar -czf "$results.tar.gz.new" --exclude="$results/states" "$results" && mv "$results.tar.gz.new" "$results.tar.gz"
		echo "The results are in the folder $results (begin with report.html), and in one file to send:"
		echo "    $PWD/$results.tar.gz"
	else
		echo "What happened is in $log"
	fi
	echo "-----------------------------------------------------------------"
	exit "$2"
}
trap 'finish "Stopped. The same command goes on after the last complete epoch." 1' INT TERM
trap 'finish "The script ended unexpectedly." 1' EXIT

say ""
say "######## $(date '+%Y-%m-%d %H:%M'), $cores threads, $([ $card = 1 ] && echo "with the graphics card" || echo "without a graphics card")"
kind=$(bash tools/find-card.sh card)
nvidia=0; [ "$kind" = nvidia ] && nvidia=1
{
	(. /etc/os-release 2> /dev/null && echo "System     ${PRETTY_NAME:-unknown}")
	echo "Kernel     $(uname -sr) $(uname -m)"
	echo "Processor  $(sed -n 's/^model name[^:]*: *//p' /proc/cpuinfo | head -n 1), $(nproc) threads"
	echo "Memory     $(awk '/MemTotal/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo) GB"
	[ $nvidia = 1 ] && echo "Card       $(timeout 20 nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader 2>&1 | head -n 1)"
	[ "$kind" = amd ] && echo "Card       AMD $(bash tools/find-card.sh chip), $(bash tools/find-card.sh memory) GB"
	echo "Compiler   $( (g++ --version || c++ --version) 2> /dev/null | head -n 1)"
} > "$results/computer.txt"
cat "$results/computer.txt"

step "Build"
TARGETS="gan posit-tune" JOBS=$cores bash build.sh --libtorch --no-tune 2>&1 | private | tee -a "$log"
[ "${PIPESTATUS[0]}" = 0 ] || finish "The build failed, see above." 1

# --------------------------------------------------------------------------------------------------------------------
step "Graphics card"
export CUDA_CACHE_PATH="$PWD/build/cache" POSIT_THREADS=$cores OMP_NUM_THREADS=$cores MKL_NUM_THREADS=$cores POSIT_USE=auto FLOAT_USE=auto
export OMP_WAIT_POLICY=passive                            # threads that wait sleep: much faster when others use the processor
visible() {
	timeout 60 build/posit-tune --list > build/cards.txt 2>&1 || return 1
	case $kind in
		nvidia) grep -qi nvidia build/cards.txt ;;
		amd) grep -qiE "amd|radeon|gfx" build/cards.txt ;;
	esac
}
# fetch <package> <version as a pattern>: unpacks a package from the archive of Arch Linux into the folder opencl
fetch() {
	local from=https://archive.archlinux.org/packages/${1:0:1}/$1 file
	file=$(curl -fsSL --retry 2 --max-time 60 "$from/" | grep -oE "$1-$2-x86_64\.pkg\.tar\.zst" | sort -Vu | tail -n 1)
	[ -n "$file" ] || { say "The archive of Arch has no $1 for $2"; return 1; }
	say "Fetching $from/$file"
	curl -fsSL --retry 2 --max-time 300 -o "opencl/$file" "$from/$file" || { say "It did not arrive"; return 1; }
	bsdtar -xf "opencl/$file" -C opencl 2> /dev/null || tar --zstd -xf "opencl/$file" -C opencl || { say "It cannot be unpacked"; return 1; }
}
use_own() { export LD_LIBRARY_PATH="$PWD/opencl/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" OCL_ICD_VENDORS="$PWD/opencl/etc/OpenCL/vendors"; }
if [ $card = 0 ]; then
	POSIT_USE=cpu FLOAT_USE=cpu
	say "Not used"
else
	if ! visible && [ $nvidia = 1 ]; then
		version=$(cat /sys/module/nvidia/version 2> /dev/null)
		if [ -n "$version" ] && [ "$(cat opencl/version 2> /dev/null)" = "$version" ]; then use_own
		elif [ -n "$version" ]; then
			say "OpenCL does not find the card, probably because the package opencl-nvidia is not installed."
			say "The part of the driver $version that is missing goes to the folder opencl. The system stays as it is."
			rm -rf opencl; mkdir opencl
			if fetch opencl-nvidia "${version//./\\.}-[0-9.]+" && fetch ocl-icd "[0-9.]+-[0-9.]+"; then echo "$version" > opencl/version; use_own; fi
		fi
	fi
	if visible; then tee -a "$log" < build/cards.txt
	elif [ $nvidia = 1 ]; then
		say "OpenCL still does not find the card. Please run this once, and then this script again:"
		say "    sudo pacman -S --needed opencl-nvidia ocl-icd"
		say "If the versions do not match: sudo pacman -Syu, then restart the computer. To go on without the card: bash gan.sh --no-card"
		finish "The posits cannot use the graphics card." 1
	elif [ "$kind" = amd ]; then
		say "OpenCL does not find the card. Please run this once, and then this script again:"
		say "    $(bash tools/find-card.sh opencl)"
		say "$(bash tools/find-card.sh note)"
		say "To go on without the card: bash gan.sh --no-card"
		finish "The posits cannot use the graphics card." 1
	else say "OpenCL finds none, so the processor computes the posits"; fi
fi
# Half a minute with all threads. A different graphics card or driver makes the programs repeat it on their own
[ -s build/posit-tune.txt ] || { step "Looking for the fastest settings"; build/posit-tune 2>&1 | private | tee -a "$log"; }

# --------------------------------------------------------------------------------------------------------------------
channels=256 more=()
[ $trial = 1 ] && { channels=16; epochs=2; more=(--batches 20); }
early=20; [ "$epochs" -lt 100 ] && early=$(((epochs + 4) / 5))
report() {
	command -v python3 > /dev/null || { say "No Python, so no report.html"; return; }
	python3 tools/gan_report.py full --channels $channels --folder "$results" -o "$results/report.html" > /dev/null 2>> "$log" || say "report.html could not be made, see $log"
}
failed=
# train <type> <epochs>: goes on where the last run ended
train() {
	step "$1 up to epoch $2, $(date '+%H:%M')"
	build/gan "$1" --name full --channels $channels --epochs "$2" --resume --output "$results" --states "$states" "${more[@]}" 2>&1 | private | tee -a "$log"
	[ "${PIPESTATUS[0]}" = 0 ] || { say "$1 failed"; failed="$failed $1"; }
	report
}
floats=(float32)
if [ $card = 1 ] && build/gan --card 2>&1 | private | tee -a "$log"; [ "${PIPESTATUS[0]}" = 0 ]; then
	floats=(float32 bfloat16 float16)
	FLOAT_USE=gpu                                         # no silent change to the processor in the middle of the night
elif [ $trial = 1 ]; then floats=(float32 bfloat16 float16)
else say "LibTorch computes on the processor. bfloat16 and float16 would take days there and are left out"; fi

# the floats take minutes on a card. Then a first impression of both posits, and then the rest
for type in "${floats[@]}"; do train "$type" "$epochs"; done
for until in "$early" "$epochs"; do
	for type in posit16_2 posit8_2; do train "$type" "$until"; done
done
[ -z "$failed" ] || finish "Something failed:$failed. The rest is complete. The same command tries again." 1
finish "Done. Thank you!" 0
