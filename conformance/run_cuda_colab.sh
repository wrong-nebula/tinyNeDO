#!/usr/bin/env bash
# CUDA conformance on a Google Colab GPU, driven from this machine with the Colab CLI
# (`uv tool install google-colab-cli`; sign in once with `colab sessions`).
#
#   conformance/run_cuda_colab.sh [--gpu T4] [--runs N] [--keep]
#
# Packs the scenes and uploads them, native/cuda, the runner and the FP16 v3 weights to a new
# Colab GPU session. There it builds the extension and runs conformance/run_cuda.py N times. It
# downloads the results into conformance/out/results/cuda-*, stops the session (it spends compute
# units; --keep leaves it running) and compares them against the goldens. The gradient scatter
# is order-independent (native/cuda/csrc/grad_fixed.cuh), so with N >= 2 every later run must
# also be bit-identical to the first.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=T4; RUNS=1; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift ;;
    --runs) RUNS="$2"; shift ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

SESSION="tinynedo-cuda-$$"
WORK="$(mktemp -d)"
cleanup() {
  if [ "$KEEP" = 0 ]; then colab stop -s "$SESSION" >/dev/null 2>&1 || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT

node conformance/pack_scenes.mjs
# COPYFILE_DISABLE: no macOS "._*" metadata files next to the packs.
COPYFILE_DISABLE=1 tar czf "$WORK/bundle.tgz" native/cuda/csrc native/cuda/include conformance/run_cuda.py \
  conformance/lib/tnpk.py conformance/out/packs weights/tiny_nedo_v3_w32.f16.bin

colab new -s "$SESSION" --gpu "$GPU"
colab upload -s "$SESSION" "$WORK/bundle.tgz" /content/bundle.tgz
status=0
colab exec -s "$SESSION" --timeout 0 --env "RUNS=$RUNS" -f conformance/colab_cuda_job.py || status=$?
colab download -s "$SESSION" /content/cuda_results.tgz "$WORK/cuda_results.tgz"
[ "$KEEP" = 1 ] && echo "session $SESSION left running: stop it with 'colab stop -s $SESSION'"
[ "$status" = 0 ] || { echo "the CUDA runner failed on Colab (exit $status)" >&2; exit "$status"; }

rm -rf conformance/out/results/cuda-*
mkdir -p conformance/out/results
tar xzf "$WORK/cuda_results.tgz" -C conformance/out/results
node conformance/compare.mjs --require cuda-scalar,cuda-wmma

# Each later run against the first, with compare.mjs's determinism check (--rerun) over just the
# CUDA results. Only its determinism rows count here: the comparison above covered the rest.
det=0
for r in $(seq 2 "$RUNS"); do
  rm -rf "$WORK/first" "$WORK/again" "$WORK/determinism.json"
  mkdir -p "$WORK/first" "$WORK/again"
  for v in cuda-scalar cuda-wmma; do
    cp -R "conformance/out/results/$v" "$WORK/first/$v"
    cp -R "conformance/out/results/$v-run$r" "$WORK/again/$v"
  done
  node conformance/compare.mjs --results "$WORK/first" --rerun "$WORK/again" \
    --report "$WORK/determinism.json" > /dev/null || true
  node -e '
    const rows = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).rows
      .filter((x) => x.check.startsWith("determinism"));
    const bad = rows.filter((x) => !x.ok);
    for (const x of bad) console.error(`  ${x.variant} ${x.scene}: ${x.check}, ${x.value} ${x.unit}`);
    console.log(`run ${process.argv[2]} against run 1: ${rows.length - bad.length} of ${rows.length} bit-identical`);
    process.exit(rows.length > 0 && bad.length === 0 ? 0 : 1);
  ' "$WORK/determinism.json" "$r" || det=1
done
[ "$det" = 0 ] || { echo "a later run differs from the first" >&2; exit 1; }
