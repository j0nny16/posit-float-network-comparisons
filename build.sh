#!/usr/bin/env bash
# build.sh: builds everything for this computer and finds the fastest settings.
#   bash build.sh                    fetches the libraries and the images, builds, runs posit-tune
#   bash build.sh --libtorch         also fetches LibTorch, for the networks in floats. tools/find-card.sh says which one fits:
#                                    for cards of NVIDIA (2.4 GB), for cards of AMD (4.5 GB) or for the processor (180 MB)
#   bash build.sh --libtorch cpu     the same, but choose: cpu, cuda or rocm (AMD)
#   bash build.sh --no-tune          leaves posit-tune out; the programs run it when they need it
#   bash build.sh --tune             only runs posit-tune again, for example after an update of the graphics driver
#   bash build.sh --cifar            also fetches CIFAR-10 for resnet (170 MB)
#   bash build.sh --stories          also fetches the language model stories15M of llama2.c and stories to test it on (83 MB)
# From the environment: FORMATS (posit types of compare, see CMakeLists.txt), TARGETS (only these programs), JOBS (compilers at once).
# Installs nothing and needs no sudo. Everything stays in this folder.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
fail() { echo "ERROR: $*" >&2; exit 1; }
torch=
tune=1
extra=
while [ $# -gt 0 ]; do
	case $1 in
		--libtorch)
			case ${2:-} in
				cpu|cuda|rocm) torch=$2; shift ;;
				*) torch=$(bash tools/find-card.sh libtorch)
					echo "Card: $(bash tools/find-card.sh card) $(bash tools/find-card.sh chip), so LibTorch for $torch"
					note=$(bash tools/find-card.sh note); [ -z "$note" ] || echo "$note" ;;
			esac ;;
		--no-tune) tune=0 ;;
		--cifar) extra="$extra cifar" ;;
		--stories) extra="$extra stories" ;;
		--tune) [ -x build/posit-tune ] || fail "build first: bash build.sh"; exec build/posit-tune ;;
		*) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2 ;;
	esac
	shift
done
# CMake comes as a program that needs no installation (55 MB), if there is none
if ! command -v cmake > /dev/null && [ "$(uname -m)" = x86_64 ]; then
	version=3.31.10
	cmake=cmake-$version-linux-x86_64
	if [ ! -x "libs/$cmake/bin/cmake" ]; then
		echo "== CMake"
		curl -fL --retry 3 --retry-all-errors -sS "https://github.com/Kitware/CMake/releases/download/v$version/$cmake.tar.gz" -o "libs/$cmake.tar.gz"
		echo "3cb3dd247b6a1de2d0f4b20c6fd4326c9024e894cebc9dc8699758887e566ca7  libs/$cmake.tar.gz" | sha256sum -c --quiet || fail "CMake did not arrive intact"
		tar -xzf "libs/$cmake.tar.gz" -C libs
		rm -f "libs/$cmake.tar.gz"
	fi
	export PATH="$PWD/libs/$cmake/bin:$PATH"
fi
missing=
for program in cmake make curl gunzip sha256sum unzip; do command -v $program > /dev/null || missing="$missing $program"; done
command -v c++ > /dev/null || command -v g++ > /dev/null || missing="$missing g++"
if [ -n "$missing" ]; then
	echo "Missing programs:$missing"
	if command -v pacman > /dev/null; then echo "    sudo pacman -S --needed gcc cmake make curl unzip"
	elif command -v apt > /dev/null; then echo "    sudo apt install g++ cmake make curl unzip"
	elif command -v dnf > /dev/null; then echo "    sudo dnf install gcc-c++ cmake make curl unzip"
	elif command -v zypper > /dev/null; then echo "    sudo zypper install gcc-c++ cmake make curl unzip"; fi
	exit 1
fi

echo "== Libraries"
if [ ! -e libs/fastposit/include/sw/universal/number/posit/batch.hpp ] || [ ! -e libs/posit-neuralnet/include/positnn/utils/parallel.hpp ] || [ ! -e libs/posit-gpu/matmul.hpp ]; then
	command -v git > /dev/null || fail "git is missing"
	git submodule update --init --depth 1
fi

echo "== Images"
# fetch <folder> <address> <name> <checksum of the unpacked file>
fetch() {
	local file=data/$1/$3
	[ -s "$file" ] && return
	mkdir -p "data/$1"
	curl -fL --retry 3 --retry-all-errors -sS "$2/$3.gz" -o "$file.gz"
	gunzip -c "$file.gz" > "$file.part"
	echo "$4  $file.part" | sha256sum -c --quiet || fail "$file did not arrive intact"
	mv "$file.part" "$file"
	rm -f "$file.gz"
}
mnist=https://ossci-datasets.s3.amazonaws.com/mnist
fashion=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
fetch MNIST $mnist train-images-idx3-ubyte ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db
fetch MNIST $mnist train-labels-idx1-ubyte 65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5
fetch MNIST $mnist t10k-images-idx3-ubyte 0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7
fetch MNIST $mnist t10k-labels-idx1-ubyte ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2
fetch FashionMNIST $fashion train-images-idx3-ubyte c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888
fetch FashionMNIST $fashion train-labels-idx1-ubyte bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9
fetch FashionMNIST $fashion t10k-images-idx3-ubyte 5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b
fetch FashionMNIST $fashion t10k-labels-idx1-ubyte 0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34
[ -z "$extra" ] || bash tools/fetch.sh $extra

options=()
if [ -n "$torch" ]; then
	folder=libs/libtorch-$torch
	if [ ! -e "$folder/complete" ]; then
		echo "== LibTorch ($torch)"
		case $torch in cpu) kind=cpu need=2 ;; cuda) kind=cu130 need=9 ;; rocm) kind=rocm6.4 need=25 ;; esac
		free=$(df -Pk . | awk 'NR == 2 { print int($4 / 1048576) }')
		[ "$free" -ge $need ] || fail "LibTorch needs $need GB of free space for a moment, there are $free"
		mkdir -p "$folder"
		screen=/dev/null                                      # the bar belongs on the screen, not into a log
		if (: > /dev/tty) 2> /dev/null; then screen=/dev/tty; fi
		curl -fL --retry 5 --retry-all-errors --progress-bar -C - "https://download.pytorch.org/libtorch/$kind/libtorch-shared-with-deps-2.9.1%2B$kind.zip" -o "$folder.zip" 2> $screen || fail "LibTorch did not arrive. The same command goes on where it stopped"
		unzip -q -o "$folder.zip" -d "$folder"
		rm -f "$folder.zip"
		# This package lacks four libraries of CUDA. NVIDIA has them on PyPI, here in the versions that PyTorch names
		if [ $torch = cuda ]; then
			echo "== CUDA libraries (450 MB)"
			while read -r name checksum address; do
				curl -fL --retry 5 --retry-all-errors -sS "https://files.pythonhosted.org/packages/$address" -o "$folder/$name.whl" || fail "$name did not arrive. The same command tries again"
				echo "$checksum  $folder/$name.whl" | sha256sum -c --quiet || fail "$name did not arrive intact"
				unzip -q -o -j "$folder/$name.whl" "nvidia/*/$name.so*" -d "$folder/libtorch/lib"
				rm -f "$folder/$name.whl"
			done <<-'END'
				libcusparse efcf0b01e3a0827c144feff5391456b8a06e9ce63dcd51c0943e32e605251952 ba/e8/b3f7a87cc719dca926c7baee92f2544de8909573a4126c85a9f1625431e8/nvidia_cusparse-12.6.2.49-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
				libcufft 9f160b1f018e80bcb0d7c0fa50564b042fa26b13edc1b1ff14b6375a9edd2812 9b/9f/e298b66e584ad25bd78ad4a45b061fe7bb57a1ec011128089404ce3fcc7d/nvidia_cufft-12.0.0.15-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
				libcurand 1aee33a5da6e1db083fe2b90082def8915f30f3248d5896bcec36a579d941bfc a5/9f/be0a41ca4a4917abf5cb9ae0daff1a6060cc5de950aec0396de9f3b52bc5/nvidia_curand-10.4.0.35-py3-none-manylinux_2_27_x86_64.whl
				libnvJitLink bc3179be558329ef9687884c6faa27cdc0659bdbc642432ec8cc6cc00d182627 95/39/726edebeb76f3efc25c79f885429fa1227c9d200e20ea219bf724b382e19/nvidia_nvjitlink-13.0.39-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl
			END
		fi
		touch "$folder/complete"
	fi
	options+=("-DTORCH=$PWD/$folder/libtorch")
fi

[ -z "${FORMATS:-}" ] || options+=("-DFORMATS=$FORMATS")
options+=(-UNETS)                                                # the networks of today, not those of an earlier build
echo "== Build, takes a few minutes"
cmake -S . -B build "${options[@]}" > build.log 2>&1 || { tail -20 build.log; fail "cmake, see build.log"; }
grep "^-- LibTorch" build.log | cut -c4- || true
jobs=$(awk '/MemAvailable/ { print int($2 / 1300000) }' /proc/meminfo)          # a compiler needs this much memory
[ "$jobs" -ge 1 ] || jobs=1
[ "$jobs" -le "$(nproc)" ] || jobs=$(nproc)
[ "$jobs" -le "${JOBS:-$jobs}" ] || jobs=$JOBS
# shellcheck disable=SC2086
cmake --build build -j "$jobs" ${TARGETS:+--target $TARGETS} >> build.log 2>&1 || { grep -m 5 -E "error|Error" build.log; fail "the compiler, see build.log"; }

if [ $tune = 1 ]; then
	echo "== Looking for the fastest settings"
	build/posit-tune
	echo
	echo "Done. For example:"
	echo "    build/compare classify posit8_2 posit16_2"
	echo "    build/gan posit16_2 --epochs 1"
fi
