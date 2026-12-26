"""
Modal Launcher for 10,000-Step Training Runs

Trains one preset on one seed for 10,000 steps on an L40S and saves the run
folder to a Modal volume. The image copies moe_emergence/ from the working tree,
so train.py runs as it is on disk. W&B stays offline since the image has no API
key, and its offline folder is saved with the run.

Usage (from the repo root):
    uv run modal run scripts/modal_train.py --preset moe-main --seed 123 --smoke
    uv run modal run --detach scripts/modal_train.py --preset moe-main --seed 123
    uv run modal volume get moe-emergence-runs moe-main-s123 checkpoints
"""

import shutil
import subprocess

import modal

NAME = "moe-emergence-runs"
PYTHON = "/repo/.venv/bin/python"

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


@app.function(timeout=1200)
def check_eval_set() -> None:
    """Checks the eval set against the saved manifests."""
    subprocess.run([PYTHON, "-m", "scripts.check_eval_set"], cwd="/repo", check=True)


@app.function(gpu="L40S", timeout=3 * 60 * 60, volumes={"/out": volume})
def train(preset: str, seed: int, max_steps: int, run_name: str) -> None:
    """
    Trains one run and saves its folder to the volume.

    Args:
        preset (str): Preset name from train.py, such as ``"dense"`` or ``"moe-main"``.
        seed (int): Training seed. The data split keeps train.py's default data seed.
        max_steps (int): Number of optimizer steps, which also sets the schedule length.
        run_name (str): Folder name for the run on the volume.
    """
    subprocess.run(
        [
            PYTHON,
            "-m",
            "moe_emergence.train",
            "--preset",
            preset,
            "--seed",
            str(seed),
            "--max-steps",
            str(max_steps),
            "--run-name",
            run_name,
            # skipping the 500-step snapshots, which stay in /tmp and are never used
            "--save-every",
            str(max_steps),
            "--device",
            "cuda",
            "--wandb-offline",
            "--output-dir",
            "/tmp/ckpt",
        ],
        cwd="/repo",
        check=True,
    )
    # leaving out the resumable snapshot, about 3 GB
    shutil.copytree(
        f"/tmp/ckpt/{run_name}",
        f"/out/{run_name}",
        ignore=shutil.ignore_patterns("ckpt-step-*"),
        dirs_exist_ok=True,
    )
    # keeping the offline W&B folder, since router metrics are only logged there
    shutil.copytree("/repo/wandb", f"/out/{run_name}/wandb", dirs_exist_ok=True)
    volume.commit()


@app.local_entrypoint()
def main(preset: str = "dense", seed: int = 42, smoke: bool = False) -> None:
    # showing what the image is built from, since it copies the working tree
    subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True)
    subprocess.run(["git", "status", "--short", "--untracked-files=no"], check=True)
    # raising here when the eval set differs, so training never starts
    check_eval_set.remote()
    if smoke:
        train.remote(preset, seed, 30, f"smoke-{preset}-s{seed}")
    else:
        train.remote(preset, seed, 10_000, f"{preset}-s{seed}")
