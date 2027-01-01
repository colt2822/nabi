#!/bin/sh
# Works both next to the tarballs and inside an extracted release.
set -eu
umask 022
export LC_ALL=C
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
prefix=${PREFIX:-}
variant=cpu

fail() { echo "nabi installer: $*" >&2; exit 1; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix) prefix=${2:?missing prefix}; shift 2 ;;
        --cuda) variant=cuda; shift ;;
        -h|--help) echo "Usage: $0 [--prefix DIR] [--cuda]"; exit 0 ;;
        *) fail "unknown option $1 (try --help)" ;;
    esac
done
prefix=${prefix:-${HOME:?set HOME or pass --prefix}/.local}
case "$prefix" in /*) ;; *) prefix="$PWD/$prefix" ;; esac
[ "$(uname -s -m)" = "Linux x86_64" ] || fail "requires Linux x86-64"
python3 -B -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail "requires Python 3.10 or newer"
cd "$here"
[ -f SHA256SUMS ] || fail "missing SHA256SUMS"
if [ ! -f RELEASE ]; then
    # Select from this build's manifest, even if older tarballs remain in the directory.
    archive=$(awk -v kind="$variant" '$2 ~ ("^nabi-[A-Za-z0-9._+-]+-linux-x86_64-" kind "[.]tar[.]gz$") {print $2}' SHA256SUMS)
    [ -f "$archive" ] || fail "expected one $variant archive listed in SHA256SUMS"
    awk -v name="$archive" '$2 == name' SHA256SUMS | sha256sum --strict -c -
    temp=$(mktemp -d)
    trap 'rm -rf -- "$temp"' EXIT
    tar -xzf "$archive" -C "$temp"
    "$temp/${archive%.tar.gz}/install.sh" --prefix "$prefix"
    exit
fi

sha256sum --strict --quiet -c SHA256SUMS
name=$(cat RELEASE)
echo "$name" | grep -Eq '^nabi-[A-Za-z0-9._+-]+-linux-x86_64-(cpu|cuda)$' || fail "invalid RELEASE"
[ "$variant" = cpu ] || [ -f build/libnabi_cuda.so ] || [ -f build/nabi_qwen4_cuda ] || fail "this is a CPU archive"
mkdir -p -- "$prefix/lib/nabi" "$prefix/bin"
store="$prefix/lib/nabi"
dest="$store/$name"
link="$prefix/bin/nabi"
if [ -e "$link" ] || [ -L "$link" ]; then
    case $(readlink -- "$link" || true) in
        ../lib/nabi/nabi-*/bin/nabi) ;;
        *) fail "$link already exists. Choose another --prefix or move it first." ;;
    esac
fi

temp=$(mktemp -d "$store/.install.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
if [ -e "$dest" ] || [ -L "$dest" ]; then
    if [ -L "$dest" ] || ! cmp -s SHA256SUMS "$dest/SHA256SUMS"; then
        fail "different files already exist at $dest"
    fi
    (cd "$dest" && sha256sum --strict --quiet -c SHA256SUMS)
else
    # Copy only the manifest's files, never local models or configuration.
    mkdir "$temp/package"
    cut -c 67- SHA256SUMS | xargs -d '\n' cp --parents -t "$temp/package" --
    cp SHA256SUMS "$temp/package/"
    (cd "$temp/package" && sha256sum --strict --quiet -c SHA256SUMS && build/nabi --help >/dev/null)
    mv -T -- "$temp/package" "$dest"
fi
ln -s "../lib/nabi/$name/bin/nabi" "$temp/nabi"
mv -Tf -- "$temp/nabi" "$link"
echo "Installed $name at $link"
echo "Try: $link doctor"
