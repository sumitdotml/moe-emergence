import pytest
from transformers import AutoTokenizer

from moe_emergence import analysis


@pytest.fixture
def tokenizer():
    return AutoTokenizer.from_pretrained("gpt2", cache_dir=str(analysis.HF_CACHE))


def use_math_texts(monkeypatch, word: str) -> None:
    texts = [f"{word} problem {i} " * 10 for i in range(100)]
    monkeypatch.setattr(analysis, "load_math_data", lambda max_size_mb: (texts, {}))


def test_eval_blocks_leave_the_manifest_alone(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setattr(analysis, "CACHE_DIR", tmp_path)
    use_math_texts(monkeypatch, "first")
    analysis.build_domain_eval_blocks("math", tokenizer)
    manifest = tmp_path / "eval_manifests" / "math.json"
    saved = manifest.read_bytes()

    analysis.build_domain_eval_blocks("math", tokenizer)
    assert manifest.read_bytes() == saved


def test_eval_blocks_stop_when_the_eval_set_differs(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setattr(analysis, "CACHE_DIR", tmp_path)
    use_math_texts(monkeypatch, "first")
    analysis.build_domain_eval_blocks("math", tokenizer)
    manifest = tmp_path / "eval_manifests" / "math.json"
    saved = manifest.read_bytes()

    use_math_texts(monkeypatch, "second")
    with pytest.raises(ValueError, match="math eval set differs"):
        analysis.build_domain_eval_blocks("math", tokenizer)
    assert manifest.read_bytes() == saved
