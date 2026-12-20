#!/usr/bin/env bash
# Builds and installs Ginkgo (OpenMP backend only), which precond/parilut.hpp needs.
# Does nothing if the same version, built with the same compiler for the same CPU, is already
# there. run_experiments.sh calls this before it builds.
#
#   scripts/install_ginkgo.sh
#
# Environment:
#   GINKGO_PREFIX   install directory            (default: $HOME/opt/ginkgo)
#   GINKGO_VERSION  release to build             (default: 1.11.0)
#   GINKGO_WORK     directory with src/ and build/, reused if present and kept afterwards.
#                   Put a Ginkgo checkout in src/ on a machine without internet access.
#                   (default: a temporary directory, removed afterwards)
#   GINKGO_JOBS     parallel compile jobs        (default: one per physical core, 2 GB of memory each)

set -euo pipefail

PREFIX="${GINKGO_PREFIX:-$HOME/opt/ginkgo}"
VERSION="${GINKGO_VERSION:-1.11.0}"
STAMP="$PREFIX/.sam-hpc-build"

# The library is built with -march=native.
WANT="ginkgo $VERSION | g++ $(g++ -dumpfullversion) | $(lscpu | sed -n 's/^Model name: *//p' | head -1)"

if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
	echo "Ginkgo is already installed in $PREFIX ($WANT)"
	exit 0
fi
if [ ! -f "$STAMP" ] && [ -d "$PREFIX" ] && [ -n "$(ls -A "$PREFIX")" ]; then
	echo "error: $PREFIX is not empty and was not created by this script;" \
	     "set GINKGO_PREFIX to another directory" >&2
	exit 1
fi

if [ -n "${GINKGO_WORK:-}" ]; then
	WORK="$GINKGO_WORK"
	mkdir -p "$WORK"
else
	WORK="$(mktemp -d "${TMPDIR:-/tmp}/ginkgo-build.XXXXXX")"
	trap 'rm -rf "$WORK"' EXIT
fi

if [ -z "${GINKGO_JOBS:-}" ]; then
	cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
	mem_jobs=$(awk '/^MemAvailable/ {print int($2 / 2097152)}' /proc/meminfo)
	GINKGO_JOBS=$(( mem_jobs < cores ? mem_jobs : cores ))
	[ "$GINKGO_JOBS" -ge 1 ] || GINKGO_JOBS=1
fi

if [ ! -d "$WORK/src" ]; then
	git -c advice.detachedHead=false clone --depth 1 --branch "v$VERSION" \
		https://github.com/ginkgo-project/ginkgo.git "$WORK/src"
fi

echo "Building Ginkgo $VERSION with $GINKGO_JOBS jobs into $PREFIX ..."
cmake -S "$WORK/src" -B "$WORK/build" \
	-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_FLAGS="-march=native" \
	-DCMAKE_INSTALL_PREFIX="$PREFIX" \
	-DGINKGO_BUILD_OMP=ON -DGINKGO_BUILD_REFERENCE=ON \
	-DGINKGO_BUILD_CUDA=OFF -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF -DGINKGO_BUILD_MPI=OFF \
	-DGINKGO_BUILD_TESTS=OFF -DGINKGO_BUILD_EXAMPLES=OFF -DGINKGO_BUILD_BENCHMARKS=OFF \
	-DGINKGO_ENABLE_HALF=OFF -DGINKGO_ENABLE_BFLOAT16=OFF
cmake --build "$WORK/build" -j "$GINKGO_JOBS"
mkdir -p "$PREFIX"
echo "incomplete" > "$STAMP"   # an interrupted install is redone
cmake --install "$WORK/build"
echo "$WANT" > "$STAMP"
echo "Installed: $WANT"
