#!/usr/bin/env bash
# Build from the checkout, never from a possibly machine-specific build/ or compiler cache.
set -euo pipefail
umask 022
export LC_ALL=C
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
out="$root/dist"
version=
cuda_lib=
qwen4=
qwen4_archs="80 86 89 120"   # RTX 30 and A100, RTX 40, RTX 50: one program with kernels for all of them

usage() {
    echo "Usage: $0 [--version NAME] [--out-dir DIR] [--cuda-lib /path/to/libnabi_cuda.so] [--qwen4-engine build|/path/to/nabi_qwen4_cuda]"
    echo "Build a CPU archive and, with prebuilt files from the same revision, a CUDA archive. It gets what is given: libnabi_cuda.so for"
    echo "Qwen3 and the like, nabi_qwen4_cuda for Qwen4. --qwen4-engine build compiles the latter here for sm_${qwen4_archs// /, sm_};"
    echo "that needs nvcc 12.8 or newer and the headers of cuBLAS, and no GPU. Set NVCC and QWEN4_CC as for make."
}
while (($#)); do
    case $1 in
        --version) version=${2:?missing version}; shift 2 ;;
        --out-dir) out=${2:?missing output directory}; shift 2 ;;
        --cuda-lib) cuda_lib=$(realpath -e -- "${2:?missing CUDA library}"); shift 2 ;;
        --qwen4-engine|--qwen4-bin) # the second is the older name
            qwen4=${2:?missing Qwen4 engine}
            [[ $qwen4 == build ]] || qwen4=$(realpath -e -- "$qwen4")
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ $(uname -s -m) == "Linux x86_64" ]] || { echo "Build on Linux x86-64." >&2; exit 1; }
if [[ -n $cuda_lib ]]; then
    # Inspect a supplied library without loading it on the build host.
    if ! readelf -h "$cuda_lib" | grep 'Machine:.*X86-64' >/dev/null ||
       ! nm -D --defined-only "$cuda_lib" | grep ' T nabi_cuda_create$' >/dev/null; then
        echo "Expected a Linux x86-64 libnabi_cuda.so exporting nabi_cuda_create." >&2
        exit 1
    fi
fi
# The same for the Qwen4 engine: one for a single card must not go out, nor one that wants a toolkit or a newer glibc than Ubuntu 22.04 has.
check_qwen4() {
    local needs newest
    readelf -h "$1" 2>/dev/null | grep 'Machine:.*X86-64' >/dev/null && grep -aF "NABI_QWEN4_ARCHS=$qwen4_archs" "$1" >/dev/null ||
        { echo "Expected a Linux x86-64 nabi_qwen4_cuda built with QWEN4_ARCH='$qwen4_archs'." >&2; exit 1; }
    needs=$(readelf -dW "$1" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
    if grep -Ev '^(libz|libstdc\+\+|libm|libgcc_s|libc|libdl|libpthread|librt|ld-linux-x86-64)\.so' <<<"$needs" >&2; then
        echo "nabi_qwen4_cuda must not need the libraries above." >&2; exit 1
    fi
    newest=$(readelf -VW "$1" | grep -o 'GLIBC_2\.[0-9]*' | sort -Vu | tail -n 1)
    [[ $(printf '%s\n' "$newest" GLIBC_2.35 | sort -V | tail -n 1) == GLIBC_2.35 ]] || { echo "nabi_qwen4_cuda needs $newest; the limit is GLIBC_2.35." >&2; exit 1; }
}
[[ -z $qwen4 || $qwen4 == build ]] || check_qwen4 "$qwen4"
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd)
cd "$root"
version=${version:-$(git describe --tags --always --dirty 2>/dev/null || echo dev)}
[[ $version =~ ^[A-Za-z0-9][A-Za-z0-9._+-]{0,79}$ ]] || { echo "Invalid version: $version" >&2; exit 2; }
epoch=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct 2>/dev/null || echo 0)}
[[ $epoch =~ ^[0-9]+$ ]] || { echo "Invalid SOURCE_DATE_EPOCH." >&2; exit 2; }
work=$(mktemp -d /tmp/nabi-release.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
stage="$work/runtime"
build="$stage/build"
mkdir -p "$build" "$stage"/{bin,tools,deploy,assets,docs} "$work"/{artifacts,check-bin,home}

# No global AVX flags. The kernels dispatch on AVX2/FMA/F16C at runtime.
# Link by soname and look up siblings after extraction, even under a different HOME.
cc=("${CC:-cc}" -std=c11 -O3 -march=x86-64 -mtune=generic -Iinclude -Wall -Wextra)
shared=(-D_GNU_SOURCE -fPIC -shared "-Wl,-z,defs")
local_libs=("-L$build" "-Wl,-rpath,\$ORIGIN")
"${cc[@]}" "${shared[@]}" src/nabi_{block_runner,3bit_cpu,kernel}.c -pthread -lm -o "$build/libnabi_block.so"
"${cc[@]}" "${shared[@]}" src/nabi_{run,kv_vault,kv_quant,ngram}.c -fopenmp -pthread "${local_libs[@]}" \
    -lnabi_block -ldl -lz -lm -o "$build/libnabi_run.so"
"${cc[@]}" "${shared[@]}" src/nabi_sample.c -lm -o "$build/libnabi_sample.so"
# The CLI only needs POSIX. Avoid glibc 2.38's C23 strtoull dependency with newer GNU headers.
"${cc[@]}" -D_POSIX_C_SOURCE=200809L -DNABI_CLI_TOK -fopenmp src/nabi_{cli,tok}.c "${local_libs[@]}" \
    -lnabi_run -lnabi_block -ldl -lz -lm -o "$build/nabi"

if [[ $qwen4 == build ]]; then
    mkdir "$work/qwen4"
    make -B qwen4-cuda BUILD="$work/qwen4" QWEN4_ARCH="$qwen4_archs"
    qwen4="$work/qwen4/nabi_qwen4_cuda"
    check_qwen4 "$qwen4"
fi

install -m 755 bin/nabi "$stage/bin/"
install -m 755 scripts/install.sh "$stage/"
install -m 644 LICENSE README.md "$stage/"
install -m 644 assets/nabi_wordmark{,_light}.svg "$stage/assets/"
install -m 644 docs/NABI_V{3,4}_SPEC.md docs/QWEN4_NABI_V5.md docs/{CLIENTS,BAKEOFF,RUNPOD_TEMPLATE}.md "$stage/docs/"
install -m 644 tools/nabi_{arch,batch_scheduler,format,grammar,inspect,pull,qwen4,run,serve,setup,ux,warm,webui}.py "$stage/tools/"
install -m 644 tools/nabi_bakeoff_{data,engines}.py tools/nabi_bakeoff_models.json tools/nabi_humaneval.py "$stage/tools/"
install -m 755 tools/{nabi_bakeoff,nabi_bench_compare,qwen4_run}.py "$stage/tools/"
install -m 644 deploy/{README.md,nabi-server@.service,8081.env.example,8082.env.example} "$stage/deploy/"
install -m 755 scripts/install.sh "$work/artifacts/"
ln -s "$(command -v python3)" "$work/check-bin/python3"

package() {
    local name="nabi-$version-linux-x86_64-$1"
    local bundle="$work/$name" check="$work/check-$1"
    cp -a "$stage" "$bundle"
    echo "$name" > "$bundle/RELEASE"
    if [[ $1 == cuda && -n $cuda_lib ]]; then
        install -m 755 "$cuda_lib" "$bundle/build/libnabi_cuda.so"
    fi
    if [[ $1 == cuda && -n $qwen4 ]]; then
        install -m 755 "$qwen4" "$bundle/build/nabi_qwen4_cuda"
        install -m 644 tools/qwen4_run.py "$bundle/tools/"
    fi
    (cd "$bundle" && find . -type f -print0 | sort -z | xargs -0 sha256sum > "$work/manifest")
    mv "$work/manifest" "$bundle/SHA256SUMS"
    tar --format=gnu --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$epoch" -C "$work" -cf - "$name" \
        | gzip -n > "$work/artifacts/$name.tar.gz"

    # Test exactly the shipped bytes, without a compiler, CUDA, source cache or checkout on PATH.
    mkdir "$check"
    tar -xzf "$work/artifacts/$name.tar.gz" -C "$check"
    (cd "$check/$name" && sha256sum --strict --quiet -c SHA256SUMS)
    local run=(env -i HOME="$work/home" PATH="$work/check-bin" CUDA_VISIBLE_DEVICES= "$check/$name/bin/nabi")
    (cd "$check" && "${run[@]}" doctor && "${run[@]}" bench --mock)
    if [[ -f $check/$name/build/nabi_qwen4_cuda ]]; then # starts without a toolkit or a driver
        [[ $(env -i "$check/$name/build/nabi_qwen4_cuda" --archs) == "$qwen4_archs" ]] || { echo "The packaged Qwen4 engine does not start." >&2; exit 1; }
    fi
}

package cpu
if [[ -n $cuda_lib || -n $qwen4 ]]; then
    package cuda
    [[ -n $cuda_lib ]] || echo "note: the CUDA archive has no libnabi_cuda.so (--cuda-lib), so only Qwen4 runs on the GPU" >&2
    [[ -n $qwen4 ]] || echo "note: the CUDA archive has no nabi_qwen4_cuda (--qwen4-engine), so Qwen4 does not run" >&2
fi
(cd "$work/artifacts" && sha256sum -- *.tar.gz install.sh > SHA256SUMS)
install -m 644 "$work/artifacts/"*.tar.gz "$work/artifacts/SHA256SUMS" "$out/"
install -m 755 "$work/artifacts/install.sh" "$out/"
(cd "$out" && sha256sum --strict -c SHA256SUMS)
echo "Release files in $out"
