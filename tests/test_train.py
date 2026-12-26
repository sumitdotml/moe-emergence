import json
import sys

import pytest

from moe_emergence import train


def fake_texts(max_size_mb: float) -> tuple[list[str], dict]:
    return [f"text number {i} " * 20 for i in range(100)], {}


def test_run_summary_keeps_collapse_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    for loader in ["load_code_data", "load_math_data", "load_prose_data"]:
        monkeypatch.setattr(train, loader, fake_texts)
    monkeypatch.setattr(train, "check_collapse", lambda aux, n: (True, "forced"))
    # skipping the model files, since only run_summary.json is checked here
    monkeypatch.setattr(train, "save_model_snapshot", lambda *args: None)
    monkeypatch.setattr(train, "save_full_checkpoint", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            *("--preset", "no-lb", "--run-name", "collapse"),
            *("--output-dir", str(tmp_path), "--device", "cpu"),
            *("--max-steps", "300", "--block-size", "32", "--batch-size", "1"),
            *("--grad-accum-steps", "1", "--moe-layers", "11", "--num-experts", "2"),
            "--wandb-offline",
        ],
    )

    train.train(train.parse_args())

    with open(tmp_path / "collapse" / "run_summary.json") as f:
        summary = json.load(f)
    # the third check in a row is at step 200, since collapse is checked every 100
    assert summary["stopped_reason"] == "collapse"
    assert summary["collapse_step"] == 200
    assert summary["collapse_detail"] == "forced"
    assert summary["final_step"] == 200


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
