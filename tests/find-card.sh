#!/usr/bin/env bash
# tests/find-card.sh: tools/find-card.sh on made-up computers. Prints what is wrong, returns 0 if nothing is
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 2
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
failed=0 count=0
new() { root=$work/$1; mkdir -p "$root/proc" "$root/dev"; echo "Linux" > "$root/proc/version"; }
# gpu <number> <vendor> [<bytes> <gfx_target_version>]
gpu() {
	local d=$root/sys/class/drm n=$root/sys/class/kfd/kfd/topology/nodes/$1
	mkdir -p "$d/card$1/device" "$d/renderD$((128 + $1))/device"
	echo "$2" | tee "$d/card$1/device/vendor" > "$d/renderD$((128 + $1))/device/vendor"
	[ $# -ge 3 ] || return
	echo "$3" > "$d/renderD$((128 + $1))/device/mem_info_vram_total"
	mkdir -p "$n"; printf 'simd_count 192\ngfx_target_version %s\ndrm_render_minor %s\n' "$4" $((128 + $1)) > "$n/properties"
}
expect() {                                               # <card> <libtorch> <chip> <part of the note>
	local is; count=$((count + 1))
	is=$(FIND_CARD_ROOT=$root bash tools/find-card.sh)
	for line in "card=$1" "libtorch=$2" "chip=$3"; do grep -qx "$line" <<< "$is" || { echo "${root##*/}: not $line"; failed=1; }; done
	if [ -n "$4" ]; then grep -q "^note=.*$4" <<< "$is"; else grep -qx "note=" <<< "$is"; fi || { echo "${root##*/}: $(grep ^note= <<< "$is")"; failed=1; }
}
new nothing; expect none cpu "" ""
new nvidia; mkdir -p "$root/proc/driver/nvidia"; echo 595 > "$root/proc/driver/nvidia/version"; gpu 0 0x10de; expect nvidia cuda "" ""
new intel; gpu 0 0x8086; expect other cpu "" ""
new amd-and-integrated; gpu 0 0x1002 536870912 100306; gpu 1 0x1002 25753026560 110000; : > "$root/dev/kfd"; expect amd rocm gfx1100 ""
new amd-first; gpu 0 0x1002 25753026560 110000; gpu 1 0x1002 536870912 100306; : > "$root/dev/kfd"; expect amd rocm gfx1100 ""
new only-integrated; gpu 0 0x1002 536870912 100306; : > "$root/dev/kfd"; expect other cpu "" ""
new unknown-chip; gpu 0 0x1002 8573157376 100302; : > "$root/dev/kfd"; expect amd cpu gfx1032 "does not know the chip gfx1032"
new letters; gpu 0 0x1002 68702699520 90010; : > "$root/dev/kfd"; expect amd rocm gfx90a ""
new no-kfd; gpu 0 0x1002 25753026560 110000; expect amd cpu gfx1100 "/dev/kfd is missing"
new intel-and-amd; gpu 0 0x8086; gpu 1 0x1002 17163091968 120001; : > "$root/dev/kfd"; expect amd rocm gfx1201 ""
new wsl; echo "Linux microsoft" > "$root/proc/version"; mkdir -p "$root/opt/rocm-7/lib"; : > "$root/opt/rocm-7/lib/librocdxg.so.1"; expect amd cpu "" "WSL"
if [ "$(id -u)" != 0 ]; then new no-group; gpu 0 0x1002 25753026560 110000; : > "$root/dev/kfd"; chmod 0 "$root/dev/kfd"; expect amd rocm gfx1100 "usermod"; fi
[ $failed = 0 ] && echo "All right: $count computers"
exit $failed
