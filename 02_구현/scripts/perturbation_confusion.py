from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from defect_cls.data import CLASSES, CLASS_TO_INDEX, eval_transform
from defect_cls.model import load_checkpoint
from defect_cls.paths import PROCESSED_DATA_ROOT, resolve_project_path
from defect_cls.perturbation import apply_perturbation
from defect_cls.train import read_manifest, resolve_device

SCAN_CONFIGS = (
    ("clean", "clean", 0.0),
    ("noise_sigma15", "noise", 15.0),
    ("noise_sigma30", "noise", 30.0),
    ("blur_r1", "blur", 1.0),
    ("blur_r3", "blur", 3.0),
    ("brightness_0.6", "brightness", 0.6),
    ("brightness_1.4", "brightness", 1.4),
)


class PerturbedValSet(Dataset):
    def __init__(self, rows: list[dict], kind: str, level: float, transform, image_mode: str = "RGB") -> None:
        self.rows = [row for row in rows if row["split"] == "val"]
        if not self.rows:
            raise ValueError("no val rows")
        self.kind = kind
        self.level = level
        self.transform = transform
        self.image_mode = image_mode

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = apply_perturbation(Image.open(resolve_raw(row["filepath"])), self.kind, self.level)
        image = image.convert(self.image_mode)
        return self.transform(image), CLASS_TO_INDEX[row["class_label"]]


def resolve_raw(filepath: str) -> Path:
    from defect_cls.paths import resolve_raw_path  # noqa: PLC0415

    return resolve_raw_path(filepath)


def scan_confusion(model, loader, device) -> dict:
    model.eval()
    targets: list[int] = []
    preds: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    for target, pred in zip(targets, preds):
        confusion[target][pred] += 1
    per_class = {}
    for index, name in enumerate(CLASSES):
        support = sum(confusion[index])
        correct = confusion[index][index]
        per_class[name] = {
            "support": support,
            "correct": correct,
            "missed": support - correct,
            "recall": round(correct / support, 4) if support else None,
        }
    false_alarms = {name: sum(confusion[other][index] for other in range(len(CLASSES)) if other != index)
                    for index, name in enumerate(CLASSES)}
    return {
        "num_samples": len(targets),
        "accuracy": round(sum(confusion[i][i] for i in range(len(CLASSES))) / max(1, len(targets)), 4),
        "confusion_matrix": confusion,
        "class_order": list(CLASSES),
        "per_class_recall": per_class,
        "false_alarms_into_class": false_alarms,
        "total_missed": sum(per_class[name]["missed"] for name in CLASSES),
        "total_false_alarms": sum(false_alarms.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-class confusion under deterministic input perturbations (complements ood_scan.py)"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DATA_ROOT / "manifest.csv")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint_path = resolve_project_path(args.checkpoint)
    manifest_path = resolve_project_path(args.manifest)
    model, checkpoint = load_checkpoint(checkpoint_path, map_location=str(device))
    model.to(device)
    image_mode = checkpoint.get("config", {}).get("image_mode", "RGB")
    transform = eval_transform(image_mode=image_mode)
    rows = read_manifest(manifest_path)

    results = []
    for name, kind, level in SCAN_CONFIGS:
        dataset = PerturbedValSet(rows, kind, level, transform, image_mode=image_mode)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        stats = scan_confusion(model, loader, device)
        stats["config"] = name
        stats["kind"] = kind
        stats["level"] = level
        results.append(stats)
        misses = {cls: info["missed"] for cls, info in stats["per_class_recall"].items() if info["missed"]}
        print(
            f"{name:<16} acc={stats['accuracy']:.4f} missed={stats['total_missed']}/{stats['num_samples']} "
            f"false_alarms={stats['total_false_alarms']} per-class missed={misses or '{}'}"
        )

    payload = {
        "checkpoint": str(checkpoint_path),
        "experiment": checkpoint["experiment"],
        "seed": checkpoint["seed"],
        "split": "val",
        "note": "결정론 입력 변형에 대한 per-class 혼동행렬 (외부 이미지 미사용, 노이즈 시드 고정). 외부 OOD·도메인 일반화 평가가 아니다. 회귀 유틸리티이며 ood_scan.py의 정확도·신뢰도 결과를 대체하지 않는다.",
        "torch": torch.__version__,
        "device": str(device),
        "results": results,
    }
    out_path = resolve_project_path(args.out) if args.out else checkpoint_path.parent / "perturbation-confusion.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
