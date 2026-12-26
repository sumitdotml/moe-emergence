"""
Eval Set Check

Rebuilds each domain's eval split and compares it with the manifest saved in
.cache/eval_manifests. Exits with an error if any domain differs.

Usage:
    uv run python -m scripts.check_eval_set
"""

import hashlib
import json
import sys

from moe_emergence.data import (
    CACHE_DIR,
    load_code_data,
    load_math_data,
    load_prose_data,
    split_texts_for_eval,
)

LOADERS = {"code": load_code_data, "math": load_math_data, "prose": load_prose_data}

mismatched = []
for domain, loader in LOADERS.items():
    with open(CACHE_DIR / "eval_manifests" / f"{domain}.json") as f:
        saved = json.load(f)
    texts, _ = loader(max_size_mb=saved["size_mb"])
    _, eval_texts = split_texts_for_eval(texts, saved["seed"])
    sha = hashlib.sha256("".join(eval_texts).encode()).hexdigest()
    print(f"{domain}: {len(eval_texts)} texts, sha256 {sha[:12]}")
    if sha != saved["sha256"] or len(eval_texts) != saved["n_texts"]:
        mismatched.append(domain)

if mismatched:
    sys.exit(f"eval set differs from the saved manifest for {mismatched}")
