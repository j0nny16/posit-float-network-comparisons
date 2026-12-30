#!/usr/bin/env bash
# fetch.sh: data that only some programs need. Into data/, only what is not there yet, and checked
#   bash tools/fetch.sh cifar      CIFAR-10 for `compare resnet`: copied from the examples of PositNN if they are in libs/, otherwise 170 MB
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
		mkdir -p data/CIFAR10/cifar-10-batches-bin
		here=libs/posit-neuralnet/examples/cifar10_cifarnet/dataset
		if (cd "$here" 2> /dev/null && sha256sum -c --quiet) <<-'END' 2> /dev/null
			cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5  data_batch_1.bin
			a591ca11fa1708a91ee40f54b3da4784ccd871ecf2137de63f51ada8b3fa57ed  data_batch_2.bin
			bbe8596564c0f86427f876058170b84dac6670ddf06d79402899d93ceea26f67  data_batch_3.bin
			014e562d6e23c72197cc727519169a60359f5eccd8945ad5a09d710285ff4e48  data_batch_4.bin
			755304fc0b379caeae8c14f0dac912fbc7d6cd469eb67a1029a08a39453a9add  data_batch_5.bin
			8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b  test_batch.bin
		END
		then cp "$here"/*.bin data/CIFAR10/cifar-10-batches-bin/; touch data/CIFAR10/complete; continue; fi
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
