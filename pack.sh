#!/usr/bin/env bash
# pack.sh: makes posit-float-network-comparisons.zip, for a computer without git: this project as it is here, with the
# parts of the libraries that are needed to build it. Data, LibTorch and results are left out; gan.sh fetches the first two
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
name=posit-float-network-comparisons
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
to=$work/$name
mkdir -p "$to"
# copy <repository> <what>...: the files that git knows
copy() {
	local from=$1; shift
	mkdir -p "$to/$from"
	git -C "$from" ls-files -z -- "$@" | tar -C "$from" --null --no-recursion -T - -c | tar -C "$to/$from" -x
}
copy . ':!libs' ':!.gitmodules' ':!.gitignore'
copy libs/fastposit LICENSE README.md include
copy libs/posit-neuralnet LICENSE README.md include
copy libs/posit-gpu ':!libs' ':!.gitmodules' ':!.gitignore'
for word in "$HOME" "$(id -un)" "$(hostname)"; do
	if grep -rlF -- "$word" "$to"; then echo "pack.sh: the files above mention this computer or its user, nothing is packed" >&2; exit 1; fi
done
# zip knows no time zones, and make does not like files from the future
find "$to" -exec touch -d "2 days ago" {} +
rm -f "$name.zip"
(cd "$work" && zip -q -r -X "$OLDPWD/$name.zip" "$name")
echo "$name.zip: $(find "$to" -type f | wc -l) files, $(du -k "$name.zip" | cut -f1) kB"
