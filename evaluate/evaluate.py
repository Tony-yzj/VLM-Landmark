"""Run the cross-domain test protocol or score saved landmark predictions."""

import argparse
import gc
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
import predict

CROP_MODES = {"artface": "vlm", "cariface": "native", "fsw": "vlm"}
DATASETS = ("300w", "cofw", *CROP_MODES)


def load_rows(path):
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in handle if line.strip()]
        else:
            rows = json.load(handle)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a nonempty list of records in {path}")
    return rows


def index_rows(rows):
    indexed = {}
    for row in rows:
        key = row.get("id", row.get("image_path"))
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"Expected a unique face ID, got {key!r}")
        indexed[key] = row
    return indexed


def target_points(row):
    annotation = row.get("annotation", {})
    return row.get("gt", row.get("landmarks_xy", annotation.get("landmarks")))


def face_box(row):
    if "bbox_xywh" in row:
        x, y, w, h = row["bbox_xywh"]
        bbox = (x, y, x + w, y + h)
    else:
        bbox = row.get("bbox", row.get("annotation", {}).get("bbox"))
    if bbox is None:
        raise ValueError("Live inference requires a face bounding box for every image")
    return predict.validate_bbox(bbox)


def run_inference(args, manifest):
    cases = []
    for key, row in manifest.items():
        name = row.get("image", row.get("image_path"))
        if not name:
            raise ValueError(f"Missing image path for {key}")
        path = args.image_root / Path(name).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        cases.append((key, path, face_box(row)))

    predict.configure_runtime()
    observer = predict.load_geometry_observer(args.base, args.landmark_adapter)
    geometry = {}
    for index, (key, path, bbox) in enumerate(cases, 1):
        geometry[key] = predict.predict_geometry(predict.read_rgb(path), bbox, observer)
        if index % 25 == 0 or index == len(cases):
            print(f"Landmark VLM {index}/{len(cases)}", file=sys.stderr, flush=True)
    del observer
    gc.collect()
    predict.torch.cuda.empty_cache()

    state_observer = None

    def state_for_image(path):
        nonlocal state_observer
        if state_observer is None:
            state_observer = predict.load_state_observer(args.base, args.state_adapter)
        return predict.predict_state(predict.read_rgb(path), state_observer)

    results = {}
    with TemporaryDirectory(prefix="vlmark-test-star-") as temporary:
        aligner = predict.load_star(args, temporary)
        for index, (key, path, bbox) in enumerate(cases, 1):
            landmarks, expert, _, trace = predict.refine_landmarks(
                path, bbox, CROP_MODES[args.dataset], geometry[key], aligner, state_for_image,
            )
            results[key] = {
                "id": key, "landmarks": landmarks.tolist(), "star": expert.tolist(), "trace": trace,
            }
            if index % 25 == 0 or index == len(cases):
                print(f"STAR and refinement {index}/{len(cases)}", file=sys.stderr, flush=True)
    return results


def landmark_array(values, point_count, key):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (point_count, 2) or not np.isfinite(array).all():
        raise ValueError(f"Expected {point_count} finite pairs for {key}")
    return array


def nme(prediction, target, normalizer):
    return float(np.linalg.norm(prediction - target, axis=1).mean() / normalizer * 100)


def metrics(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "NME": float(values.mean()),
        "FR10": float(np.mean(values > 10.0) * 100),
        "AUC10": float(np.maximum(1 - values / 10, 0).mean()),
    }


def score(manifest, predictions, dataset):
    missing = manifest.keys() - predictions.keys()
    extra = predictions.keys() - manifest.keys()
    if missing or extra:
        raise ValueError(f"Prediction IDs differ from manifest: {len(missing)} missing, {len(extra)} extra")

    point_count = 29 if dataset == "cofw" else 68
    normalizations = {"outer_eye": (8, 9), "pupil_center": (16, 17)} if dataset == "cofw" else {
        "outer_eye": (36, 45)
    }
    methods = {"VLMark": [], "STAR": []}
    errors = []
    have_star = ["star" in row for row in predictions.values()]
    if any(have_star) and not all(have_star):
        raise ValueError("Supply STAR coordinates for every test face or omit the STAR field")
    for key, item in manifest.items():
        row = predictions[key]
        prediction = landmark_array(row.get("landmarks", row.get("prediction")), point_count, key)
        target = landmark_array(target_points(item), point_count, key)
        expert = landmark_array(row["star"], point_count, key) if "star" in row else None
        errors_by_method = {"VLMark": {}, "STAR": {}}
        for name, (left, right) in normalizations.items():
            normalizer = np.linalg.norm(target[left] - target[right])
            if normalizer <= 0:
                raise ValueError(f"Zero {name} normalization distance for {key}")
            errors_by_method["VLMark"][name] = nme(prediction, target, normalizer)
            if expert is not None:
                errors_by_method["STAR"][name] = nme(expert, target, normalizer)
        record = {"id": key, "landmarks": prediction.tolist(), "NME": errors_by_method["VLMark"]}
        methods["VLMark"].append(errors_by_method["VLMark"])
        if expert is not None:
            record["star"] = expert.tolist()
            record["STAR_NME"] = errors_by_method["STAR"]
            methods["STAR"].append(errors_by_method["STAR"])
        if "trace" in row:
            record["trace"] = row["trace"]
        errors.append(record)

    results = {
        method: {name: metrics([entry[name] for entry in per_face]) for name in normalizations}
        for method, per_face in methods.items() if per_face
    }
    return results, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Benchmark JSON or JSONL")
    parser.add_argument("--image-root", type=Path, help="Root for relative manifest image paths")
    parser.add_argument("--predictions", type=Path, help="Score a saved JSON or JSONL prediction list")
    parser.add_argument("--output", type=Path, required=True)
    predict.add_model_arguments(parser, required=False)
    args = parser.parse_args()
    args.manifest = args.manifest.expanduser().resolve()
    args.image_root = args.image_root.expanduser().resolve() if args.image_root else args.manifest.parent
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    manifest = index_rows(load_rows(args.manifest))
    if args.predictions:
        predictions = index_rows(load_rows(args.predictions.expanduser().resolve()))
    else:
        if args.dataset not in CROP_MODES:
            parser.error("Score saved source-protocol predictions with --predictions for 300W or COFW")
        predict.validate_model_arguments(parser, args)
        for key, row in manifest.items():
            landmark_array(target_points(row), 68, key)
        predictions = run_inference(args, manifest)

    summary, per_face = score(manifest, predictions, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"dataset": args.dataset, "metrics": summary, "per_face": per_face},
                  handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
