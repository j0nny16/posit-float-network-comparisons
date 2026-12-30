#!/usr/bin/env bash
# fetch.sh: data that only some programs need. Into data/, only what is not there yet, and checked
#   bash tools/fetch.sh cifar      CIFAR-10 for `compare resnet` (170 MB)
#   bash tools/fetch.sh stories    for `story`: the language model stories15M and the vocabulary of llama2.c, and stories
#                                  of TinyStories that it was not trained on (83 MB)
set -euo pipefail
cd "$(dirname "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")")"
fail() { echo "ERROR: $*" >&2; exit 1; }
get() {                                                  # <file> <address> <checksum>
	[ -s "$1" ] && return
	mkdir -p "$(dirname "$1")"
	curl -fL --retry 3 --retry-all-errors -sS "$2" -o "$1.part"
	echo "$3  $1.part" | sha256sum -c --quiet || fail "$1 did not arrive intact"
	mv "$1.part" "$1"
}
[ $# -gt 0 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 2; }
for what in "$@"; do case $what in
	cifar)
		[ ! -e data/CIFAR10/complete ] || continue
		get data/CIFAR10/cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd
		tar -xzf data/CIFAR10/cifar-10-binary.tar.gz --no-same-owner -C data/CIFAR10
		touch data/CIFAR10/complete
		rm data/CIFAR10/cifar-10-binary.tar.gz ;;
	stories)
		get data/stories/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a
		get data/stories/tokenizer.bin https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361
		get data/stories/TinyStoriesV2-GPT4-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt 6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d ;;
	*) fail "there is no $what: cifar or stories" ;;
esac; done
