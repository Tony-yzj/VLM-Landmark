"""Build an explicit doubled COFW-29 train meta with mirrored samples.

This creates a new meta where each original sample appears twice:
1. original sample
2. mirrored sample with ``force_mirror=true``

The training pipeline already understands ``force_mirror`` and will apply the
horizontal flip after crop/patch projection using the COFW-29 flip index map.
"""

from __future__ import annotations

import json
import pathlib


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE_META = PROJECT_ROOT / "dataset" / "COFW" / "train.json"
OUTPUT_META = (
    PROJECT_ROOT
    / "train"
    / "crossdomain-test"
    / "runs"
    / "cofw29_doubledmirror_mild_r32_lr1e5_e20_20260705"
    / "cofw_train_doubled_force_mirror.json"
)


def main() -> None:
    samples = json.loads(SOURCE_META.read_text())
    doubled = []
    for item in samples:
        clean_item = dict(item)
        clean_item.pop("force_mirror", None)
        doubled.append(clean_item)

        mirrored_item = dict(item)
        mirrored_item["force_mirror"] = True
        doubled.append(mirrored_item)

    OUTPUT_META.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_META.write_text(json.dumps(doubled, ensure_ascii=False, indent=2))
    print(f"[cofw-force-mirror-meta] source={SOURCE_META}")
    print(f"[cofw-force-mirror-meta] output={OUTPUT_META}")
    print(f"[cofw-force-mirror-meta] original={len(samples)} doubled={len(doubled)}")


if __name__ == "__main__":
    main()
