"""Run neuralhubbard/run_rect.py on one Modal H100 (NeuralHubbard stack, Pallas kernels on).

    NEURALHUBBARD=~/repos/ext/NeuralHubbard modal run neuralhubbard/modal_nh.py \
        --args "--ansatz pfaffian --init tp0_L16_pfaffian --kernel --nsamples 1024" --tag pf6x48
    modal volume get qmbl-neuralhubbard pf6x48 ./modal_out/

Auth: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment.
"""
import os
import pathlib
import subprocess
import threading

import modal

HERE = pathlib.Path(__file__).resolve().parent
NH = pathlib.Path(os.environ.get("NEURALHUBBARD", "~/repos/ext/NeuralHubbard")).expanduser()
reqs = [
    line.split("#")[0].strip()
    for line in (NH / "requirements.txt").read_text().splitlines()
    if line.split("#")[0].strip() and not line.startswith(("jax", "nvidia"))
]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.11.1", *reqs)
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONUNBUFFERED": "1",
          "NEURALHUBBARD": "/root/NeuralHubbard"})
    .add_local_dir(NH, "/root/NeuralHubbard", ignore=["**/__pycache__", ".git", "data", "weights/*nngpeps*", "weights/*nnfpeps*"])
    .add_local_dir(HERE, "/root/nh", ignore=["**/__pycache__"])
    .add_local_file(HERE / "run_rect.py", "/root/run_rect.py")
)
app = modal.App("qmbl-neuralhubbard", image=image)
vol = modal.Volume.from_name("qmbl-neuralhubbard", create_if_missing=True)


@app.function(gpu="H100", memory=65536, cpu=8, timeout=4 * 3600, volumes={"/out": vol})
def run(args: str, tag: str, script: str = "run_rect.py", env: str = "") -> int:
    out = pathlib.Path("/out") / tag
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(120), True)],
                     daemon=True).start()
    cmd = f"nvidia-smi; {env} python /root/nh/{script} {args} --outdir {out}"
    with open(out / "stdout.log", "w") as f:
        rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    (out / "rc").write_text(str(rc))
    stop.set()
    vol.commit()
    return rc


@app.local_entrypoint()
def main(args: str, tag: str, script: str = "run_rect.py", env: str = ""):
    """env: e.g. "NH_NBLOCKS=8" (prefixed to the command)."""
    print("rc", run.remote(args, tag, script, env))
