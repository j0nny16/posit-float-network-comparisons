#!/usr/bin/env bash
# on-card.sh: starts compare or gan in such a way that posits reach the graphics card, although LibTorch is there
#
#   tools/on-card.sh <way> <compare|gan> <argument> ...
#
# LibTorch for AMD brings its own ROCm. If that is older than the one of the system, OpenCL of the system gets the wrong
# libraries and finds no card. The ways around it:
#   plain       none, the program as it is
#   separate    compare-posits or gan-posits, the same program without LibTorch (no judge for the images of the GAN)
#   preload     the ROCm of the system is loaded first, LibTorch uses it as well
#   own         OpenCL gets a copy of its libraries for itself (POSIT_OPENCL=own)
#   quiet       the same, and LibTorch leaves the card alone: the judge for the images of the GAN runs on the processor
#   found       the one that tools/try-card.sh has found
# Types in floats need LibTorch: with them "separate" and "quiet" are "plain". Without this script compare and gan take
# "separate" on their own, see src/separate.hpp. The number of threads is that of posit-tune
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 2
[ $# -ge 3 ] || { sed -n '2,17p' "$0"; exit 2; }
way=$1 program=$2; shift 2
if [ "$way" = found ]; then
	way=$(cat build/card-way 2> /dev/null) || { echo "tools/try-card.sh has found no way to the card"; exit 3; }
fi
unset POSIT_THREADS OMP_NUM_THREADS POSIT_OPENCL
export POSIT_SEPARATE=0
floats=0; [[ " $* " =~ \ (float32|bfloat16|float16)\  ]] && floats=1
case $way in
	plain) ;;
	separate) [ $floats = 1 ] || program=$program-posits ;;
	preload)
		for name in libhsa-runtime64.so.1 libamd_comgr.so.3 libamd_comgr.so.2; do
			file=$(ldconfig -p 2> /dev/null | awk -v n="$name" '$1 == n && /x86-64/ { print $NF; exit }')
			[ -n "$file" ] || for f in /opt/rocm*/lib/"$name"; do [ ! -e "$f" ] || file=$f; done
			[ -z "$file" ] || preload="${preload:+$preload:}$file"
		done
		[ -n "${preload:-}" ] || { echo "The ROCm of the system was not found"; exit 3; }
		export LD_PRELOAD=$preload ;;
	own) export POSIT_OPENCL=own ;;
	quiet) [ $floats = 1 ] || export POSIT_OPENCL=own FLOAT_USE=cpu ;;
	*) echo "No such way: $way"; exit 2 ;;
esac
[ -x "build/$program" ] || { echo "build/$program is not there"; exit 3; }
exec "build/$program" "$@"
