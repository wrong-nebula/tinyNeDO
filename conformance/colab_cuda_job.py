"""The part of run_cuda_colab.sh that runs on the Colab VM (through `colab exec -f`).

Unpacks /content/bundle.tgz, runs conformance/run_cuda.py RUNS times (the first run untagged,
then run2, run3, ...: run_cuda_colab.sh checks that every later run is bit-identical to the
first) and packs the results into /content/cuda_results.tgz.
"""
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/tinynedo")
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True)
with tarfile.open("/content/bundle.tgz") as bundle:
    try:
        bundle.extractall(work, filter="data")
    except TypeError:  # Python without extraction filters
        bundle.extractall(work)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip(), flush=True)

out = work / "out_cuda"
runs = int(os.environ.get("RUNS", "1"))
status = 0
for run in range(1, runs + 1):
    cmd = [sys.executable, "conformance/run_cuda.py", "conformance/out/packs", str(out),
           "weights/tiny_nedo_v3_w32.f16.bin"] + (["--tag", f"run{run}"] if run > 1 else [])
    proc = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    status = proc.wait() or status

with tarfile.open("/content/cuda_results.tgz", "w:gz") as results:
    if out.exists():
        results.add(out, arcname=".")
if status:
    raise SystemExit(f"run_cuda.py failed with exit code {status}")
