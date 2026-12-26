import subprocess
from types import SimpleNamespace

import pytest

import scripts.modal_train as modal_train


def fake_launcher(monkeypatch, check_passes: bool = True) -> list:
    calls = []

    def check() -> None:
        calls.append("check")
        if not check_passes:
            raise subprocess.CalledProcessError(1, "scripts.check_eval_set")

    monkeypatch.setattr(modal_train, "check_eval_set", SimpleNamespace(remote=check))
    monkeypatch.setattr(
        modal_train,
        "train",
        SimpleNamespace(remote=lambda *args: calls.append(("train", *args))),
    )
    monkeypatch.setattr(modal_train.subprocess, "run", lambda *args, **kw: None)
    return calls


def launch(smoke: bool) -> None:
    entrypoint = modal_train.main.info.raw_f
    assert entrypoint is not None
    entrypoint(preset="moe-main", seed=123, smoke=smoke)


@pytest.mark.parametrize(
    ("smoke", "steps", "run_name"),
    [(True, 30, "smoke-moe-main-s123"), (False, 10_000, "moe-main-s123")],
)
def test_checks_eval_set_before_training(monkeypatch, smoke, steps, run_name):
    calls = fake_launcher(monkeypatch)
    launch(smoke)
    assert calls == ["check", ("train", "moe-main", 123, steps, run_name)]


@pytest.mark.parametrize("smoke", [True, False])
def test_stops_when_eval_set_differs(monkeypatch, smoke):
    calls = fake_launcher(monkeypatch, check_passes=False)
    with pytest.raises(subprocess.CalledProcessError):
        launch(smoke)
    assert calls == ["check"]
