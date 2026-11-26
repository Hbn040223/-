"""Create a repeatable development/holdout split of the public evaluation set."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


SEED = "qzb5-omni-ad-30-v1"
HOLDOUT_FRACTION = 0.20


def make_split(audit: dict) -> dict:
    if audit["issues"]:
        raise ValueError("Resolve audit issues before creating a validation split.")
    files = audit["files"]
    train_hashes = {files[path]["sha256"] for path in audit["training_images"]}
    test_hashes = Counter(files[sample["image"]]["sha256"] for sample in audit["test_samples"])
    grouped = defaultdict(list)
    excluded = []
    development = []
    holdout = []
    for sample in audit["test_samples"]:
        digest = files[sample["image"]]["sha256"]
        if digest in train_hashes:
            excluded.append({**sample, "reason": "byte-identical to a training image"})
        else:
            grouped[sample["category"], sample["defect"]].append(sample)

    no_holdout = []
    for category in audit["categories"]:
        category_dev = []
        category_holdout = []
        for (product, _), group in sorted(grouped.items()):
            if product != category:
                continue
            eligible = [sample for sample in group if test_hashes[files[sample["image"]]["sha256"]] == 1]
            eligible.sort(key=lambda sample: sha256(f"{SEED}:{sample['image']}".encode()).digest())
            count = min(max(0, len(group) - 1), len(eligible), max(1, round(HOLDOUT_FRACTION * len(group))))
            selected = {sample["image"] for sample in eligible[:count]}
            category_holdout.extend(sample for sample in group if sample["image"] in selected)
            category_dev.extend(sample for sample in group if sample["image"] not in selected)
        if {sample["label"] for sample in category_holdout} != {0, 1}:
            no_holdout.append(category)
            category_dev.extend(category_holdout)
            category_holdout = []
        development.extend(category_dev)
        holdout.extend(category_holdout)

    return {"seed": SEED, "holdout_target_fraction_per_subtype": HOLDOUT_FRACTION,
            "development": development, "holdout": holdout, "excluded": excluded,
            "categories_without_holdout": no_holdout}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = make_split(json.loads(args.audit.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Development: {len(manifest['development'])}, holdout: {len(manifest['holdout'])}, excluded: {len(manifest['excluded'])}.")
