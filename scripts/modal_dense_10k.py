"""
Modal Launcher for the Dense Baseline on the 10,000-Step Schedule

Trains the dense GPT-2 baseline with the same 10,000-step schedule as the main
MoE run, on an L40S. The image copies moe_emergence/ from the working tree, so
train.py runs as it is on disk. W&B stays offline since the image has no API key.

Usage (from the repo root):
    uv run modal run scripts/modal_dense_10k.py --smoke
    uv run modal run --detach scripts/modal_dense_10k.py
    uv run modal volume get moe-emergence-dense-10k dense-10k checkpoints
"""

import shutil
import subprocess

import modal

NAME = "moe-emergence-dense-10k"
PYTHON = "/repo/.venv/bin/python"
TRAIN = [
    PYTHON,
    "-m",
    "moe_emergence.train",
    "--preset",
    "dense",
    "--device",
    "cuda",
    "--wandb-offline",
    "--output-dir",
    "/tmp/ckpt",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv==0.9.8")
    .add_local_file("pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file("uv.lock", "/repo/uv.lock", copy=True)
    .run_commands(
        "cd /repo && uv sync --frozen --no-dev --no-install-project --python 3.12"
    )
    .add_local_dir(".cache/eval_manifests", "/repo/.cache/eval_manifests", copy=True)
    .add_local_dir("moe_emergence", "/repo/moe_emergence", ignore=["**/__pycache__"])
    .add_local_file("scripts/check_eval_set.py", "/repo/scripts/check_eval_set.py")
)

app = modal.App(NAME, image=image)
volume = modal.Volume.from_name(NAME, create_if_missing=True)


@app.function(gpu="L40S", timeout=1200)
def smoke_test() -> None:
    """Checks the eval set against the saved manifests, then trains 30 steps."""
    subprocess.run([PYTHON, "-m", "scripts.check_eval_set"], cwd="/repo", check=True)
    subprocess.run(
        [*TRAIN, "--max-steps", "30", "--run-name", "smoke"], cwd="/repo", check=True
    )


@app.function(gpu="L40S", timeout=5400, volumes={"/out": volume})
def train() -> None:
    """Trains 10,000 steps and saves the run folder to the volume."""
    subprocess.run(
        [*TRAIN, "--max-steps", "10000", "--run-name", "dense-10k"],
        cwd="/repo",
        check=True,
    )
    # leaving out the resumable snapshots, about 1.5 GB each
    shutil.copytree(
        "/tmp/ckpt/dense-10k",
        "/out/dense-10k",
        ignore=shutil.ignore_patterns("ckpt-step-*"),
        dirs_exist_ok=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    # showing what the image is built from, since it copies the working tree
    subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True)
    subprocess.run(["git", "status", "--short", "--untracked-files=no"], check=True)
    (smoke_test if smoke else train).remote()
