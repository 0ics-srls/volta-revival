#!/usr/bin/env bash
# 0ics: compiles what the release image carries (ninfer-serve for sm_89, the peer library for sm_70, deploy/ and the
# profiles) into <out>/ninfer, with ccache in $CCACHE_DIR. Runs inside nvidia/cuda:12.8.1-devel-ubuntu24.04 (the
# workflow rilascio-0ics.yml mounts the tree on /src, the cache on /ccache and the output on /uscita). The cache survives
# between tags (actions/cache), so a tag recompiles only the translation units that changed.
#   compila-rilascio.sh <out> [jobs]
set -euo pipefail
out="${1:?uso: compila-rilascio.sh <cartella di uscita> [jobs]}"
jobs="${2:-3}"   # the runner has 4 cores and 16 GB; one nvcc of this tree takes several GB
export DEBIAN_FRONTEND=noninteractive CCACHE_DIR="${CCACHE_DIR:-/ccache}" CCACHE_BASEDIR=/src CCACHE_COMPRESS=1 \
    CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-6G}"
apt-get update -qq
apt-get install --yes -qq --no-install-recommends ccache cmake g++ libavcodec-dev libavformat-dev libavutil-dev \
    libcurl4-openssl-dev libswscale-dev libzstd-dev ninja-build pkg-config > /dev/null
ccache --zero-stats > /dev/null
cd /src
cmake -S . -B /tmp/build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build /tmp/build-89 --parallel "$jobs" --target ninfer-serve
cmake -S . -B /tmp/build-70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets \
    -DNINFER_BUILD_APPS=OFF -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build /tmp/build-70 --parallel "$jobs" --target ninfer_peer_experts
mkdir -p "$out/ninfer/bin-89" "$out/ninfer/bin-70" "$out/ninfer/scripts"
cp "$(find /tmp/build-89 -name ninfer-serve -type f -perm -u+x | head -1)" "$out/ninfer/bin-89/"
cp "$(find /tmp/build-70 -name libninfer_peer_experts.so -type f | head -1)" "$out/ninfer/bin-70/"
cp -a deploy "$out/ninfer/"
cp -a scripts/profiles "$out/ninfer/scripts/"
ccache --show-stats
