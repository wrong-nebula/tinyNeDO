#!/usr/bin/env bash
# Run the whole conformance suite: pack scenes, run every available backend,
# compare against the goldens.
#
#   conformance/run.sh                  # check
#   conformance/run.sh --bless          # re-record goldens from the reference backend, then check
#   conformance/run.sh --no-vulkan      # WebGPU only (no native toolchain needed)
#   conformance/run.sh --no-determinism # skip the run-twice bit-identity check (use on real GPUs)
#   conformance/run.sh --strict-fingerprints  # fail when output bits differ from those recorded
#                                             # for this platform (CI uses this)
#
# LP_NUM_THREADS=1 makes Mesa lavapipe single-threaded. Runs are bit-reproducible
# with any thread count (the gradient is summed in fixed point and the broadphase
# finds the same pairs whatever the schedule), but the thread count is part of the
# fingerprint key, and the fingerprints are recorded with one thread.
set -euo pipefail
cd "$(dirname "$0")"

BLESS=0; VULKAN=1; DETERMINISM=1; STRICT=0
for arg in "$@"; do
  case "$arg" in
    --bless) BLESS=1 ;;
    --no-vulkan) VULKAN=0 ;;
    --no-determinism) DETERMINISM=0 ;;
    --strict-fingerprints) STRICT=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
WEIGHTS=../weights/tiny_nedo_v3_w32.f16.bin
VK_DIR=../native/vulkan

[ -d node_modules/webgpu ] || npm ci --no-audit --no-fund
node pack_scenes.mjs
rm -rf out/results out/rerun

run_backends() { # $1 = output root
  node run_webgpu.mjs --out "$1" 2> >(grep -v "artificially reduced" >&2)
  if [ "$VULKAN" = 1 ]; then
    "$VK_DIR/build/conformance_vulkan" out/packs "$1" "$WEIGHTS" "$VK_DIR/build"
  fi
}

REQUIRE="webgpu-f32,webgpu-f32_w16"
if [ "$VULKAN" = 1 ]; then
  make -s -C "$VK_DIR" build/conformance_vulkan
  REQUIRE="$REQUIRE,vulkan-glsl450,vulkan-scalar_f16"
fi

run_backends out/results
[ "$BLESS" = 1 ] && node compare.mjs --bless

COMPARE_ARGS=(--require "$REQUIRE")
[ "$STRICT" = 1 ] && COMPARE_ARGS+=(--strict-fingerprints)
if [ "$DETERMINISM" = 1 ]; then
  run_backends out/rerun
  COMPARE_ARGS+=(--rerun out/rerun)
fi
node compare.mjs "${COMPARE_ARGS[@]}"
