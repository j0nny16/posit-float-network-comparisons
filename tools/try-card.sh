#!/usr/bin/env bash
# try-card.sh: which way do posits reach the graphics card, although LibTorch is there? Made for cards of AMD
#
#   tools/try-card.sh [<folder>]       what every program printed goes there                    default results/try-card
#
# Tries the ways of tools/on-card.sh, one after the other, and goes on when one fails or hangs.
# Every way: does the program see the card, are all bits as on the processor, how long does a step take. The last lines are a
# table. The best way goes to build/card-way, for "on-card.sh found". Takes about ten minutes. Returns 0 if at least one way
# works, 1 if none does. BATCHES=n, CHANNELS=n, LIMIT=seconds and JUDGE=0 make it shorter
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 2
out=$(readlink -m "${1:-results/try-card}") batches=${BATCHES:-60} channels=${CHANNELS:-256} limit=${LIMIT:-240} judge=()
[ "${JUDGE:-1}" = 1 ] || judge=(--no-judge)
work=$(mktemp -d "$PWD/build/try-card.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"; rm -f "$out"/*.txt build/card-way
unset POSIT_USE FLOAT_USE POSIT_REPORT POSIT_THREADS OMP_NUM_THREADS
[ -x build/compare ] && [ -x build/gan ] && [ -x build/posit-tune ] || { echo "Build first: bash build.sh --libtorch rocm"; exit 2; }

echo "== posit-tune"
[ -s build/posit-tune.txt ] && grep -q '^card ' build/posit-tune.txt || build/posit-tune --card > "$out/posit-tune.txt" 2>&1
[ ! -s "$out/posit-tune.txt" ] || grep -E "^(Card|Kernels|Fastest)|used|wrong" "$out/posit-tune.txt"
cp build/posit-tune.txt "$out/settings.txt" 2> /dev/null      # and back after every way, so that all have the same settings
grep -q '^card ' build/posit-tune.txt 2> /dev/null || { echo "posit-tune finds no card, so no way can work. See $out/posit-tune.txt"; exit 1; }

# start <way> <compare|gan> <file> <argument>...: runs the program that way, with the variables in "with"
with=()
start() {
	local way=$1 program=$2 file=$out/$3 result; shift 3
	timeout -k 10 "$limit" env "${with[@]+"${with[@]}"}" bash tools/on-card.sh "$way" "$program" "$@" > "$file" 2>&1; result=$?
	echo "returned $result" >> "$file"
	return $result
}
classify() { start "$1" compare "$2" classify "$3" --epochs 1 --batches "$batches" --seed 11; }
gan() { rm -rf "$work/states"; start "$1" gan "$2" "$3" --channels "$channels" --epochs 1 --batches "$batches" --output "$work/gan" --states "$work/states" "${@:4}" "${judge[@]+"${judge[@]}"}"; }
bits() { grep -o 'digest [0-9a-f]*' "$1" 2> /dev/null | tr '\n' ' '; }
per_batch() { sed -nE 's/^epoch +1 .* ([0-9.]+) ms per batch.*/\1/p' "$1"; }
seconds() { sed -nE 's/^epoch +1 .*training ([0-9.]+) s.*/\1/p' "$1"; }
# check <file> <file of the processor>: did the card compute, and the same?
check() {
	if grep -q "returned 124\|returned 137" "$1"; then echo "hangs"
	elif ! grep -q "returned 0" "$1"; then echo "$(tail -1 "$1")"
	elif grep -q "not used any more" "$1"; then echo "WRONG"
	elif ! grep -q "^Settings: .*graphics card .* for" "$1"; then echo "no card"
	elif [ -z "$(bits "$1")" ] || [ "$(bits "$1")" != "$(bits "$2")" ]; then echo "OTHER BITS"
	else echo "good"; fi
}

echo "== Processor"
types="posit16_2 posit8_2"
with=(POSIT_USE=cpu FLOAT_USE=cpu)
for t in $types; do classify plain "processor-classify-$t.txt" $t; gan plain "processor-gan-$t.txt" $t --no-judge; done
table=$(printf '%-10s %-14s %-24s %-24s %-24s %-24s %s' way "sees the card" "classify posit16_2" "classify posit8_2" "GAN posit16_2, ms" "GAN posit8_2, ms" "GAN float32, ms")
table+=$'\n'$(printf '%-10s %-14s %-24s %-24s %-24s %-24s %s' processor - "$(seconds "$out/processor-classify-posit16_2.txt") s" "$(seconds "$out/processor-classify-posit8_2.txt") s" \
	"$(per_batch "$out/processor-gan-posit16_2.txt")" "$(per_batch "$out/processor-gan-posit8_2.txt")" -)
works=
for way in plain separate preload own quiet; do
	echo "== $way"
	with=()
	if start $way compare "$way-cards.txt" --cards; then sees=yes; else sees=no; fi
	float=-
	if [ $way != separate ]; then                        # LibTorch has to go on working. First, so that the judge learns on the card
		with=(FLOAT_USE=gpu); gan $way "$way-gan-float32.txt" float32
		if grep -q "returned 0" "$out/$way-gan-float32.txt"; then float="good $(per_batch "$out/$way-gan-float32.txt")"; else float="fails"; fi
	fi
	cells=() fine=1
	if [ $sees = yes ]; then
		for t in $types; do                              # every layer on the card, so that all of its kernels are checked
			with=(POSIT_USE=gpu POSIT_REPORT=1); classify $way "$way-classify-$t.txt" $t
			c=$(check "$out/$way-classify-$t.txt" "$out/processor-classify-$t.txt"); [ "$c" = good ] || fine=0
			cells+=("$c $(seconds "$out/$way-classify-$t.txt") s")
		done
		for t in $types; do                              # the faster one for every layer, as in real runs
			with=(POSIT_REPORT=1); gan $way "$way-gan-$t.txt" $t
			c=$(check "$out/$way-gan-$t.txt" "$out/processor-gan-$t.txt"); [ "$c" = good ] || fine=0
			cells+=("$c $(per_batch "$out/$way-gan-$t.txt")")
		done
	else cells=(- - - -) fine=0; fi
	table+=$'\n'$(printf '%-10s %-14s %-24s %-24s %-24s %-24s %s' $way $sees "${cells[@]}" "$float")
	[ $fine = 0 ] || works="$works $way"
	cp "$out/settings.txt" build/posit-tune.txt
done
# "preload", "own" and "quiet" keep LibTorch and with it the judge, but only if its floats go on working there
for way in $works; do
	[ -s build/card-way ] || [ $way = separate ] || ! grep -q "returned 0" "$out/$way-gan-float32.txt" || echo $way > build/card-way
done
[ -s build/card-way ] || case $works in *separate*) echo separate > build/card-way ;; *[a-z]*) echo ${works##* } > build/card-way ;; esac
echo; echo "$table"; echo
echo "Works:${works:- none}$([ ! -s build/card-way ] || echo ". Best: $(cat build/card-way)")"
[ -n "$works" ]
