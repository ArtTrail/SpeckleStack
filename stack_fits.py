"""
stack_fits.py — FITS Image Stacker for Narrow-FOV Single-Star Data
===================================================================
Aligns and stacks all FITS images in a folder, producing a single
median- or mean-combined output image. Designed for speckle/binary
star narrow-FOV data (e.g., Green Team / MWO pipeline).

Usage:
    python stack_fits.py --input "C:/path/to/fits/folder"
                         --output "C:/path/to/output"
                         [--method median|mean|sum]
                         [--pattern "*.fits"]
                         [--no-align]
                         [--sigma-clip]

Requirements:
    pip install astropy astroalign numpy scipy

Author: Generated for Art Trail's astronomy pipeline
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip as astropy_sigma_clip


def load_fits_image(filepath):
    """Load a FITS file and return (data_float32, meta_dict).

    meta_dict contains only the six keywords SpeckleStack actually uses.
    All other header cards are discarded here rather than carried into the
    output file.
    """
    _WANT = ("OBJECT", "DATE-OBS", "FILTER", "EXPTIME", "INSTRUME", "TELESCOP")
    with fits.open(filepath) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                data = hdu.data.astype(np.float32)
                meta = {k: hdu.header.get(k, "N/A") for k in _WANT}
                return data, meta
    raise ValueError(f"No 2D image data found in {filepath}")


def _crosscorr_shift(img, reference):
    """
    Compute the sub-pixel (dy, dx) shift of img relative to reference using
    skimage.registration.phase_cross_correlation, then apply it with
    scipy.ndimage.shift (which accepts float offsets).
    Works with a single dominant source -- ideal for speckle / single-star data.
    """
    from skimage.registration import phase_cross_correlation
    from scipy.ndimage import shift as nd_shift

    shift_yx, _, _ = phase_cross_correlation(reference, img, upsample_factor=100)
    dy, dx = float(shift_yx[0]), float(shift_yx[1])
    shifted = nd_shift(img, (dy, dx), mode="constant", cval=0.0)
    return shifted.astype(np.float32), (dy, dx)


def align_images(images, reference_idx=0):
    """
    Align all images to the reference frame using FFT phase cross-correlation
    (skimage.registration.phase_cross_correlation, upsample_factor=100).
    Works with a single dominant source -- ideal for speckle / single-star data.
    Returns (aligned_list, success_mask).
    """
    reference = images[reference_idx]
    aligned = []
    success_mask = []

    for i, img in enumerate(images):
        if i == reference_idx:
            aligned.append(reference.copy())
            success_mask.append(True)
            continue
        try:
            shifted, (dy, dx) = _crosscorr_shift(img, reference)
            aligned.append(shifted)
            print(f"    Frame {i+1:03d}  shift=({dy:+.2f}, {dx:+.2f} px)")
            success_mask.append(True)
        except Exception as e:
            print(f"    [!] Could not align frame {i+1:03d}: {e} — skipping")
            success_mask.append(False)

    return aligned, success_mask


def stack_images(aligned_images, method="median", sigma_clip=False):
    """Combine aligned images into a single stacked image."""
    cube = np.stack(aligned_images, axis=0)  # shape: (N, H, W)

    if sigma_clip:
        print(f"  Sigma-clipping cube ({cube.shape[0]} frames)...")
        clipped = astropy_sigma_clip(cube, sigma=3.0, axis=0, masked=True)
        cube = clipped.filled(np.nan)

    if method == "median":
        stacked = np.nanmedian(cube, axis=0)
    elif method == "mean":
        stacked = np.nanmean(cube, axis=0)
    elif method == "sum":
        stacked = np.nansum(cube, axis=0)
    else:
        raise ValueError(f"Unknown method: {method}")

    return stacked.astype(np.float32)


def build_output_header(meta, n_frames, method, sigma_clip):
    """Build a clean minimal FITS header from scratch.

    Accepts the meta dict returned by load_fits_image (or any mapping with
    the same keys).  Writes only the fields we actually care about -- no
    acquisition-software garbage is carried over.
    """
    hdr = fits.Header()
    hdr["SIMPLE"]   = (True,              "conforms to FITS standard")
    hdr["BITPIX"]   = (-32,               "array data type (float32)")
    hdr["OBJECT"]   = (meta.get("OBJECT",   "N/A"), "Target object name")
    hdr["DATE-OBS"] = (meta.get("DATE-OBS", ""),    "Date of observation")
    hdr["FILTER"]   = (meta.get("FILTER",   "N/A"), "Filter")
    hdr["EXPTIME"]  = (meta.get("EXPTIME",  "N/A"), "Exposure time per frame (s)")
    hdr["INSTRUME"] = (meta.get("INSTRUME", "N/A"), "Instrument")
    hdr["TELESCOP"] = (meta.get("TELESCOP", "N/A"), "Telescope")
    hdr["NFRAMES"]  = (n_frames,           "Number of frames stacked")
    hdr["STACKMTH"] = (method.upper(),     "Stacking combination method")
    hdr["SIGCLIP"]  = (str(sigma_clip),    "Sigma clipping applied")
    hdr["HISTORY"]  =  f"Stacked {n_frames} frames using SpeckleStack ({method})"
    return hdr


def main():
    parser = argparse.ArgumentParser(
        description="Align and stack narrow-FOV FITS images of a single star."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Directory containing raw FITS frames"
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output directory (default: same as input)"
    )
    parser.add_argument(
        "--method", "-m", default="median",
        choices=["median", "mean", "sum"],
        help="Combination method (default: median)"
    )
    parser.add_argument(
        "--pattern", "-p", default="*.fits",
        help="Glob pattern for FITS files (default: *.fits). "
             "Use '*.fit' or '*.fts' if needed."
    )
    parser.add_argument(
        "--no-align", action="store_true",
        help="Skip alignment (just stack in order)"
    )
    parser.add_argument(
        "--sigma-clip", action="store_true",
        help="Apply 3-sigma clipping before combining"
    )
    parser.add_argument(
        "--ref", type=int, default=0,
        help="Index of reference frame for alignment (default: 0 = first)"
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Gather files — try multiple FITS extensions
    fits_files = []
    for ext in [args.pattern, "*.fit", "*.fts", "*.FIT", "*.FITS", "*.FTS"]:
        fits_files = sorted(input_dir.glob(ext))
        if fits_files:
            break

    if not fits_files:
        print(f"No FITS files found in: {input_dir}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  stack_fits.py — FITS Image Stacker")
    print(f"{'='*60}")
    print(f"  Input dir : {input_dir}")
    print(f"  Files     : {len(fits_files)} frames")
    print(f"  Method    : {args.method}")
    print(f"  Align     : {'No' if args.no_align else 'Yes (astroalign)'}")
    print(f"  Sigma clip: {args.sigma_clip}")
    print(f"{'='*60}\n")

    # --- Load ---
    print("Loading frames...")
    images = []
    ref_header = None
    for i, f in enumerate(fits_files):
        try:
            data, hdr = load_fits_image(f)
            images.append(data)
            if i == 0:
                ref_header = hdr
            print(f"  Loaded [{i+1:03d}/{len(fits_files)}] {f.name}  shape={data.shape}")
        except Exception as e:
            print(f"  [!] Could not load {f.name}: {e}")

    if not images:
        print("No images loaded. Exiting.")
        sys.exit(1)

    # --- Align ---
    if not args.no_align:
        print(f"\nAligning {len(images)} frames to reference frame {args.ref}...")
        images, success_mask = align_images(images, reference_idx=args.ref)
        images = [img for img, ok in zip(images, success_mask) if ok]
        n_good = sum(success_mask)
        print(f"  {n_good} of {len(success_mask)} frames successfully aligned.")
    else:
        print("\nSkipping alignment (--no-align specified).")
        n_good = len(images)

    if not images:
        print("No images remaining after alignment. Exiting.")
        sys.exit(1)

    # --- Stack ---
    print(f"\nStacking {len(images)} frames ({args.method})...")
    stacked = stack_images(images, method=args.method, sigma_clip=args.sigma_clip)
    print(f"  Stack complete. Output shape: {stacked.shape}")
    print(f"  Min={stacked.min():.1f}  Max={stacked.max():.1f}  "
          f"Mean={stacked.mean():.1f}  Median={np.median(stacked):.1f}")

    # --- Save ---
    obj_name = ref_header.get("OBJECT", "TARGET").replace(" ", "_").replace("+", "p")
    date_obs = ref_header.get("DATE-OBS", "")[:10].replace("-", "")
    out_name = f"{obj_name}_{date_obs}_{args.method}_stack_{len(images)}fr.fits"
    out_path = output_dir / out_name

    out_header = build_output_header(ref_header, len(images), args.method, args.sigma_clip)
    hdu = fits.PrimaryHDU(data=stacked, header=out_header)
    hdu.writeto(out_path, overwrite=True)

    print(f"\n  ✓ Saved: {out_path}")
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
