#!/usr/bin/env python
"""
Mask generator for VQGAN training.
- First converts all .npz slices under --src to .npy (same path/name), then deletes the .npz
- Scans --src for .npy slices
- Generates ROI masks using image_mask.process_slice_mri and writes them under --dst mirroring the directory tree, saving masks as .npy
- Saves one example visualization PNG in --dst for quick inspection

Usage:
  python taming-transformers/med_vqgan/mask_generate_vqgan.py \
    --src ../../Brain/npy --dst ../../Brain/mask --example True
"""

import os
import sys
import glob
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import image_mask from parent directory
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from image_mask import process_slice_mri


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def convert_all_npz_to_npy(src_root: Path) -> int:
    """
    Convert all .npz files under src_root into .npy with identical relative paths/names,
    then delete the original .npz files. Returns the number of converted files.
    """
    npz_files = sorted(glob.glob(str(src_root / '**' / '*.npz'), recursive=True))
    converted = 0
    for f in tqdm(npz_files, desc='Converting .npz -> .npy'):
        fpath = Path(f)
        try:
            data = np.load(str(fpath), allow_pickle=True)
            if 'image' in data:
                arr = data['image']
            elif 'arr_0' in data:
                arr = data['arr_0']
            else:
                keys = list(data.keys())
                if not keys:
                    raise ValueError(f"No arrays found in {fpath}")
                arr = data[keys[0]]
            arr = np.asarray(arr)
            dst_npy = fpath.with_suffix('.npy')
            ensure_dir(dst_npy.parent)
            np.save(str(dst_npy), arr)
            # Delete original .npz only after successful save
            try:
                fpath.unlink()
            except Exception as e_del:
                print(f"[WARN] Could not delete {fpath}: {e_del}")
            converted += 1
        except Exception as e:
            print(f"[WARN] Skip conversion for {fpath}: {e}")
            continue
    return converted


def load_npy_image(npy_path: Path) -> np.ndarray:
    """Load a .npy file and normalize to [0,1], ensure 2D (H,W)."""
    arr = np.load(str(npy_path), allow_pickle=True)
    arr = np.asarray(arr)
    # Ensure 2D from common shapes
    if arr.ndim == 3:
        # assume (H,W,1) or (1,H,W)
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            # fallback: take middle channel
            arr = arr[..., arr.shape[-1] // 2]
    if arr.ndim != 2:
        raise ValueError(f"Unsupported array shape {arr.shape} in {npy_path}")
    # Expect values in [0,1]; if not, min-max normalize safely
    amin, amax = float(arr.min()), float(arr.max())
    if amax > 1.0 or amin < 0.0:
        if amax > amin:
            arr = (arr - amin) / (amax - amin)
        else:
            arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.float32)


def make_mask(img_0_1: np.ndarray) -> np.ndarray:
    # Strictly use image_mask.process_slice_mri logic
    processed, mask = process_slice_mri(img_0_1)
    if mask is None:
        raise RuntimeError("process_slice_mri returned None mask; please check image_mask.py logic or input data")
    return (mask.astype(np.float32) > 0).astype(np.float32)


def save_mask_npy(dst_npy: Path, mask_2d: np.ndarray) -> None:
    # Save as (H,W,1) float32 mask in npy
    mask = mask_2d.astype(np.float32)
    mask_hw1 = mask[:, :, None]
    ensure_dir(dst_npy.parent)
    np.save(str(dst_npy), mask_hw1)


def save_example_png(dst_root: Path, img: np.ndarray, mask: np.ndarray, rel_path: Path) -> None:
    ensure_dir(dst_root)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Image')
    axes[0].axis('off')
    # Show binary mask directly (no overlay)
    axes[1].imshow(mask, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Mask (binary)')
    axes[1].axis('off')
    plt.tight_layout()
    out_png = dst_root / f"example_{rel_path.stem}.png"
    plt.savefig(str(out_png), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate ROI masks for VQGAN training slices')
    parser.add_argument('--src', type=str, default='../../Brain/npy', help='Source root containing .npy files (will convert .npz to .npy first)')
    parser.add_argument('--dst', type=str, default='../../Brain/mask', help='Destination root for mask .npy files')
    parser.add_argument('--example', type=str, default='True', help='Save one example PNG (True/False)')
    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    dst_root = Path(args.dst).resolve()

    if not src_root.exists():
        print(f"Source folder not found: {src_root}")
        return

    # Step 1: Convert any .npz to .npy in-place and delete originals
    converted = convert_all_npz_to_npy(src_root)
    if converted > 0:
        print(f"Converted {converted} .npz files to .npy and deleted originals.")

    # Step 2: Process all .npy files
    npy_files = sorted(glob.glob(str(src_root / '**' / '*.npy'), recursive=True))
    if not npy_files:
        print(f"No .npy found under {src_root}")
        return

    example_saved = False
    print(f"Found {len(npy_files)} npy files. Generating masks into {dst_root} ...")
    for f in tqdm(npy_files):
        fpath = Path(f)
        # Mirror path under dst_root
        rel = fpath.relative_to(src_root)
        dst_npy = dst_root / rel
        try:
            img = load_npy_image(fpath)
            mask = make_mask(img)
            save_mask_npy(dst_npy, mask)
            if (args.example.lower() == 'true') and (not example_saved):
                save_example_png(dst_root, img, mask, rel)
                example_saved = True
        except Exception as e:
            print(f"[WARN] Skip {fpath}: {e}")
            continue

    print("Done.")


if __name__ == '__main__':
    main() 