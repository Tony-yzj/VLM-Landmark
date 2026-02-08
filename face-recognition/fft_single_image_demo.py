import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    vmin = float(arr.min())
    vmax = float(arr.max())
    if vmax - vmin < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = (arr - vmin) / (vmax - vmin)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def build_highpass_mask(height: int, width: int, cutoff_ratio: float) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    d0 = max(1.0, min(height, width) * float(cutoff_ratio))
    # Gaussian high-pass mask: center low-freq area is suppressed, outer high-freq is kept.
    return 1.0 - np.exp(-dist2 / (2.0 * d0 * d0))


def compute_edge_gate(gray_np: np.ndarray, threshold: float) -> np.ndarray:
    gx, gy = np.gradient(gray_np.astype(np.float32))
    mag = np.sqrt(gx * gx + gy * gy)
    mag = mag / (float(mag.max()) + 1e-6)
    gate = (mag - float(threshold)) / max(1e-6, 1.0 - float(threshold))
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


def run_fft_demo(image_path: Path, output_dir: Path, cutoff_ratio: float, alpha: float) -> None:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image, dtype=np.float32)
    h, w, _ = image_np.shape

    highpass_mask = build_highpass_mask(h, w, cutoff_ratio)

    mag_sum = np.zeros((h, w), dtype=np.float32)
    highfreq = np.zeros_like(image_np, dtype=np.float32)

    for c in range(3):
        f = np.fft.fft2(image_np[:, :, c])
        f_shift = np.fft.fftshift(f)
        mag_sum += np.log1p(np.abs(f_shift)).astype(np.float32)

        f_high = f_shift * highpass_mask
        inv = np.fft.ifft2(np.fft.ifftshift(f_high))
        highfreq[:, :, c] = np.real(inv)

    spectrum_img = normalize_to_uint8(mag_sum)
    mask_img = normalize_to_uint8(highpass_mask)

    highfreq_u8 = np.zeros_like(image_np, dtype=np.uint8)
    for c in range(3):
        highfreq_u8[:, :, c] = normalize_to_uint8(highfreq[:, :, c])

    blend = np.clip((1.0 - alpha) * image_np + alpha * highfreq_u8.astype(np.float32), 0, 255).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    image.save(output_dir / f"{stem}_original.png")
    Image.fromarray(spectrum_img, mode="L").save(output_dir / f"{stem}_fft_spectrum.png")
    Image.fromarray(mask_img, mode="L").save(output_dir / f"{stem}_highpass_mask.png")
    Image.fromarray(highfreq_u8, mode="RGB").save(output_dir / f"{stem}_highfreq.png")
    Image.fromarray(blend, mode="RGB").save(output_dir / f"{stem}_blend.png")

    print(f"Saved FFT demo results to: {output_dir}")
    print(f"- {stem}_original.png")
    print(f"- {stem}_fft_spectrum.png")
    print(f"- {stem}_highpass_mask.png")
    print(f"- {stem}_highfreq.png")
    print(f"- {stem}_blend.png")


def run_edge_boost_demo(
    image_path: Path,
    output_dir: Path,
    alpha: float,
    blur_radius: float,
    edge_threshold: float,
) -> None:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image, dtype=np.float32)
    blur_np = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    detail = image_np - blur_np

    gray = 0.299 * image_np[:, :, 0] + 0.587 * image_np[:, :, 1] + 0.114 * image_np[:, :, 2]
    edge_gate = compute_edge_gate(gray, threshold=edge_threshold)

    boosted = np.clip(image_np + float(alpha) * detail * edge_gate[:, :, None], 0, 255).astype(np.uint8)
    detail_vis = normalize_to_uint8(np.mean(np.abs(detail), axis=2))
    gate_vis = normalize_to_uint8(edge_gate)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    image.save(output_dir / f"{stem}_original.png")
    Image.fromarray(np.clip(blur_np, 0, 255).astype(np.uint8), mode="RGB").save(output_dir / f"{stem}_blur.png")
    Image.fromarray(detail_vis, mode="L").save(output_dir / f"{stem}_detail_mag.png")
    Image.fromarray(gate_vis, mode="L").save(output_dir / f"{stem}_edge_gate.png")
    Image.fromarray(boosted, mode="RGB").save(output_dir / f"{stem}_edge_boost.png")

    print(f"Saved edge-boost demo results to: {output_dir}")
    print(f"- {stem}_original.png")
    print(f"- {stem}_blur.png")
    print(f"- {stem}_detail_mag.png")
    print(f"- {stem}_edge_gate.png")
    print(f"- {stem}_edge_boost.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-image frequency/edge augmentation demo.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("image/test.jpg"),
        help="Input image path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/fft_demo"),
        help="Directory to save outputs.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="edge_boost",
        choices=["fft", "edge_boost"],
        help="Demo mode.",
    )
    parser.add_argument(
        "--cutoff-ratio",
        type=float,
        default=0.12,
        help="High-pass cutoff ratio (relative to min image side).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.35,
        help="FFT blend weight or edge-boost strength.",
    )
    parser.add_argument(
        "--blur-radius",
        type=float,
        default=1.4,
        help="Gaussian blur radius for edge-boost mode.",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=0.2,
        help="Edge gate threshold for edge-boost mode.",
    )
    args = parser.parse_args()

    if args.mode == "fft":
        run_fft_demo(args.image, args.output_dir, args.cutoff_ratio, args.alpha)
    else:
        run_edge_boost_demo(
            args.image,
            args.output_dir,
            args.alpha,
            args.blur_radius,
            args.edge_threshold,
        )


if __name__ == "__main__":
    main()
