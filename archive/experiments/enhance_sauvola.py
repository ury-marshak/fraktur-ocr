# SPDX-License-Identifier: AGPL-3.0-only
"""Binarize a scanned page for OCR: levels, Lanczos upscale, Sauvola, despeckle.

Writes a 1-bit PNG with black text on white. Pulp text settings from the
Hybrid V2 workflow in enhance-pulp-pages-curves, without any artwork, photo or
damage handling. Polarity is plain Sauvola by default, unlike that workflow:
its automatic mode blacks out text in shadowed areas. The Rust kernel in
sauvola_rust/ is built on first use.

Levels evens out lighting and contrast first (enhance.py, needs ImageMagick 7);
despeckle removes tiny isolated marks afterwards (needs SciPy). Both are on by
default. Switch them off with --levels off and --despeckle off.
"""

import argparse
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageFilter, ImageOps

import enhance as page_levels


# Pulp profile: 2x with a 101 px window on the upscaled image.
SCALE = 2.0
K = 0.15
DYNAMIC_RANGE = 128.0

# Automatic speck limit, in black pixels per megapixel of the upscaled page.
# Kept below the i-dots of small print: about 4 px on a 1300 px wide scan and
# 26 px on a 3500 px wide one. Assumes the image is a full page, not a crop.
SPECK_PER_MEGAPIXEL = 0.4

CRATE = Path(__file__).resolve().parent / "sauvola_rust"


def window_size(scale: float) -> int:
    """Return the odd window covering the same page area at any scale (101 at 2x)."""
    return 2 * round(25 * scale) + 1


@lru_cache(maxsize=1)
def _kernel():
    """Load the Rust kernel, building it if missing or older than its source."""
    name = {"darwin": "libsauvola_ocr.dylib", "win32": "sauvola_ocr.dll"}.get(
        sys.platform, "libsauvola_ocr.so")
    library = CRATE / "target" / "release" / name
    sources = [CRATE / "Cargo.toml", *(CRATE / "src").glob("*.rs")]
    if not library.is_file() or library.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        subprocess.run(["cargo", "build", "--release", "--offline", "--manifest-path",
                        CRATE / "Cargo.toml", "--target-dir", CRATE / "target"], check=True)
    function = ctypes.CDLL(str(library)).archive_sauvola_mask_v1
    function.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                         ctypes.c_double, ctypes.c_double]
    function.restype = ctypes.c_int
    return function


def _threshold(gray: Image.Image, window: int) -> Image.Image:
    """Return 255 where I < mean * (1 + K * (std / R - 1)), otherwise 0."""
    source = gray.tobytes()
    output = ctypes.create_string_buffer(len(source))
    status = _kernel()(source, len(source), output, len(source),
                       *gray.size, window, K, DYNAMIC_RANGE)
    if status:
        raise RuntimeError(f"Rust Sauvola failed (status {status})")
    return Image.frombytes("L", gray.size, output.raw)


def sauvola_mask(gray: Image.Image, window: int = window_size(SCALE),
                 polarity: str = "normal") -> Image.Image:
    """Return an ink mask (255 = ink). Auto also handles light text on dark areas."""
    if gray.mode != "L":
        raise ValueError("Expected an 8-bit grayscale (L) image")
    if polarity not in ("auto", "normal"):
        raise ValueError(f"Unknown polarity: {polarity}")
    mask = _threshold(gray, window)
    low, high = gray.getextrema()
    if polarity == "normal" or low >= 125 or high - low < 64:
        return mask
    # Reverse only where about 60% of the surrounding window is dark.
    radius = min(window // 2, max(gray.size))
    dark = gray.point([255 if v < 125 else 0 for v in range(256)])
    votes = dark.filter(ImageFilter.BoxBlur(radius))
    reverse = votes.point([255 if v >= 153 else 0 for v in range(256)])
    bounds = reverse.getbbox()
    if bounds:
        # Include the full threshold neighborhood to avoid a crop-edge seam.
        left, top, right, bottom = bounds
        r = window // 2
        box = (max(0, left - r), max(0, top - r),
               min(gray.width, right + r), min(gray.height, bottom + r))
        light = _threshold(ImageOps.invert(gray.crop(box)), window)
        mask.paste(ImageOps.invert(light), box, reverse.crop(box))
    return mask


def binarize(image: Image.Image, polarity: str = "normal",
             scale: float = SCALE) -> Image.Image:
    """Return an upscaled, 1-bit image with black ink on white paper."""
    gray = image.convert("RGB").convert("L")
    size = tuple(int(side * scale + 0.5) for side in gray.size)
    mask = sauvola_mask(gray.resize(size, Image.Resampling.LANCZOS),
                        window_size(scale), polarity)
    return ImageOps.invert(mask).convert("1", dither=Image.Dither.NONE)


def parse_scale(value: str) -> float:
    """Accept a number from 1 to 4."""
    try:
        scale = float(value)
    except ValueError:
        scale = 0
    if 1 <= scale <= 4:
        return scale
    raise argparse.ArgumentTypeError("use a number from 1 to 4")


def parse_despeckle(value: str) -> str | int:
    """Accept auto, off or a positive pixel count."""
    if value in ("auto", "off"):
        return value
    if value.isdecimal() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError("use auto, off or a positive number of pixels")


def despeckle(page: Image.Image, limit: str | int = "auto") -> tuple[Image.Image, int, int]:
    """Whiten connected black marks of at most limit pixels.

    Diagonal neighbors count as connected. Return the page, limit and number removed.
    """
    import numpy as np
    from scipy import ndimage

    if limit == "auto":
        limit = max(1, round(page.width * page.height / 1e6 * SPECK_PER_MEGAPIXEL))
    ink = ~np.asarray(page.convert("1"))
    labels, _ = ndimage.label(ink, structure=np.ones((3, 3)))
    specks = np.bincount(labels.ravel()) <= limit
    specks[0] = False  # Paper
    cleaned = Image.fromarray(~(ink & ~specks[labels]))
    return cleaned, limit, int(specks.sum())


def enhance(source: Path, output_dir: Path, polarity: str = "normal",
            levels: str = "auto", speck_limit: str | int = "auto",
            scale: float = SCALE) -> Path:
    """Binarize one page and save it as <stem>-sauvola[-levels][-despeckle].png.

    Pass "off" as levels or speck_limit to skip that step. A scale other than
    the default is added to the name, e.g. <stem>-sauvola-3x-levels.png.
    """
    source = source.resolve(strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{scale:g}x" if scale != SCALE else ""
    suffix += ("-levels" if levels != "off" else "") + ("-despeckle" if speck_limit != "off" else "")
    output = output_dir / f"{source.stem}-sauvola{suffix}.png"
    if output.resolve() == source:
        raise ValueError("Output must not replace the source image")
    with TemporaryDirectory(dir=output_dir) as work:
        page = page_levels.enhance(source, Path(work), levels) if levels != "off" else source
        with Image.open(source) as original:
            dpi = original.info.get("dpi")
        with Image.open(page) as image:
            result = binarize(ImageOps.exif_transpose(image), polarity, scale)
    if speck_limit != "off":
        result, limit, removed = despeckle(result, speck_limit)
        print(f"{source.name}: --despeckle {limit} (removed {removed} marks)")
    # Keep the physical page size: more pixels at a proportionally higher resolution.
    options = {"dpi": tuple(float(v) * scale for v in dpi)} if dpi else {}
    result.save(output, **options)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Single-page scan")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp"),
                        help="Destination for <stem>-sauvola*.png (default: tmp/)")
    parser.add_argument("--scale", type=parse_scale, default=SCALE, metavar="FACTOR",
                        help="Upscale factor per side, 1 to 4 (default: 2); the Sauvola "
                             "window scales with it")
    parser.add_argument("--polarity", choices=("normal", "auto"), default="normal",
                        help="normal (default) is plain Sauvola everywhere; auto handles "
                             "light-on-dark text but can lose dark text in shadows")
    parser.add_argument("--levels", default="auto", metavar="auto|off|BLACK%,WHITE%",
                        help="Even out lighting and stretch contrast before Sauvola: "
                             "auto (default), off, or percentages, e.g. 30%%,98%%")
    parser.add_argument("--despeckle", type=parse_despeckle, default="auto",
                        metavar="auto|off|PIXELS",
                        help="Remove marks up to this many output pixels after Sauvola: "
                             "auto (default, scales with image size), off, or a number")
    args = parser.parse_args()
    try:
        print(enhance(args.source, args.output_dir, args.polarity,
                      args.levels, args.despeckle, args.scale))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
