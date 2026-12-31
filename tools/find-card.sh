#!/usr/bin/env bash
# find-card.sh: which graphics card is there, and which LibTorch fits it. Asks only the kernel, so nothing has to be installed
#
#   tools/find-card.sh             everything, one "name=value" per line
#   tools/find-card.sh <name>      only this value
#
#   card       nvidia, amd, other (integrated graphics) or none
#   libtorch   cuda, rocm or cpu: the argument for "build.sh --libtorch"
#   chip       AMD: the name of the chip, such as gfx1100
#   memory     AMD: GB of the card
#   note       what is in the way, if anything
#   opencl     the command that installs the OpenCL driver of the card. Posits need it, see "posit-tune --list"
set -u
root=${FIND_CARD_ROOT:-}                                 # a folder with other /sys, /dev, ... for tests/find-card.sh
card=none libtorch=cpu chip= memory= note= opencl=
wsl=0; grep -qi microsoft "$root/proc/version" 2> /dev/null && wsl=1
# the chips that LibTorch 2.9.1 for ROCm was built for (PYTORCH_ROCM_ARCH in PyTorch's .ci/docker/libtorch/build.sh)
known=" gfx900 gfx906 gfx908 gfx90a gfx942 gfx1030 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201 "

nvidia() {
	[ -r "$root/proc/driver/nvidia/version" ] && return
	[ -z "$root" ] || return
	local smi; smi=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
	[ -x "$smi" ] && timeout 20 "$smi" -L > /dev/null 2>&1
}
# the card of AMD with the most memory, in bytes. That of a processor has some 512 MB, a card at least 4 GB
amd() {
	local device most=0 bytes node number version render
	for device in "$root"/sys/class/drm/renderD*/device; do
		[ "$(cat "$device/vendor" 2> /dev/null)" = 0x1002 ] || continue
		[ "$card" != none ] || card=other
		bytes=$(cat "$device/mem_info_vram_total" 2> /dev/null) || continue
		[ "${bytes:-0}" -gt "$most" ] || continue
		most=$bytes render=${device%/device} render=${render##*renderD}
	done
	[ "$most" -ge 4000000000 ] || return 1
	card=amd memory=$(((most + 536870912) / 1073741824))
	# the driver for computing knows the chip: 110000 is gfx1100, 100302 is gfx1032, 90010 is gfx90a
	for node in "$root"/sys/class/kfd/kfd/topology/nodes/*/properties; do
		number=$(awk '$1 == "drm_render_minor" { print $2 }' "$node" 2> /dev/null)
		[ "$number" = "$render" ] || continue
		version=$(awk '$1 == "gfx_target_version" { print $2 }' "$node")
		[ "${version:-0}" -gt 0 ] && chip=$(printf 'gfx%d%x%x' $((version / 10000)) $((version / 100 % 100)) $((version % 100)))
	done
	if [ ! -e "$root/dev/kfd" ]; then note="The driver of the card cannot compute: /dev/kfd is missing. It belongs to amdgpu, the usual driver of the kernel"
	elif [ -n "$chip" ] && [[ $known != *" $chip "* ]]; then note="LibTorch for AMD does not know the chip $chip, so the processor computes the floats. Posits can use the card"
	else
		libtorch=rocm
		[ -w "$root/dev/kfd" ] || note="This user may not compute on the card. Once: sudo usermod -aG render,video \$USER, then log out and in again"
	fi
}

if nvidia; then card=nvidia libtorch=cuda
elif amd; then :
elif [ $wsl = 1 ] && compgen -G "$root/opt/rocm*/lib/librocdxg.so*" > /dev/null; then
	card=amd note="LibTorch for AMD does not work under WSL, so the processor computes the floats"
elif [ $card = none ]; then
	for file in "$root"/sys/class/drm/card*/device/vendor; do [ ! -r "$file" ] || card=other; done
fi
system=; for program in pacman apt-get dnf zypper; do command -v $program > /dev/null && { system=$program; break; }; done
case $card-$system in
	nvidia-pacman) opencl="sudo pacman -S --needed opencl-nvidia ocl-icd" ;;
	nvidia-apt-get) opencl="sudo apt-get install -y ocl-icd-libopencl1" ;;
	nvidia-dnf) opencl="sudo dnf install -y ocl-icd" ;;
	amd-pacman) opencl="sudo pacman -S --needed rocm-opencl-runtime ocl-icd" ;;
	amd-apt-get) opencl="sudo apt-get install -y rocm-opencl-icd ocl-icd-libopencl1" ;;
	amd-dnf) opencl="sudo dnf install -y rocm-opencl ocl-icd" ;;
esac
for name in card libtorch chip memory note opencl; do
	if [ $# = 0 ]; then echo "$name=${!name}"; elif [ "$1" = $name ]; then echo "${!name}"; fi
done
