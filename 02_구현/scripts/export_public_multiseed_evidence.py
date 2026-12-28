"""Export path-free evaluation counts from local artifacts for public review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "data" / "artifacts"
OUTPUT = ROOT / "docs" / "evidence" / "multiseed-20261228.json"


def source(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def metric(path: Path, seed: int) -> dict:
    data, digest = source(path)
    return {
        "seed": seed,
        "source_sha256": digest,
        "manifest_sha256": data["manifest_sha256"],
        "accuracy": data["accuracy"],
        "macro_f1": data["macro_f1"],
        "per_class": data["per_class"],
        "confusion_matrix": data["confusion_matrix"],
    }


def main() -> None:
    fixed = [metric(ARTIFACTS / "baseline" / f"seed-{seed}" / "test-metrics.json", seed)
             for seed in (42, 7, 123, 2026, 3407)]
    new_split = metric(ARTIFACTS / "split7" / "baseline" / "seed-7" / "test-metrics.json", 7)
    perturbation, perturbation_sha = source(
        ARTIFACTS / "baseline" / "seed-42" / "perturbation-confusion.json"
    )
    report = {
        "scope": "NEU-CLS only; same-dataset seeds, one alternate split, synthetic input perturbations",
        "fixed_split": fixed,
        "alternate_split": new_split,
        "perturbation_source_sha256": perturbation_sha,
        "perturbations": perturbation["results"],
        "limits": "No external dataset, field deployment, or domain generalization validation.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
