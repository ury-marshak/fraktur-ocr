# SPDX-License-Identifier: AGPL-3.0-only
"""Binarize a scanned page for OCR: 2x Lanczos, then Sauvola on the whole page.

Writes a 1-bit PNG with black text on white. Pulp text settings from the
Hybrid V2 workflow in enhance-pulp-pages-curves, without any artwork, photo or
damage handling. Polarity is plain Sauvola by default, unlike that workflow:
its automatic mode blacks out text in shadowed areas. The Rust kernel in
sauvola_rust/ is built on first use.

Optional: --levels evens out lighting and contrast first (enhance.py, needs
ImageMagick 7); --despeckle removes tiny isolated marks afterwards (needs SciPy).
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


# Pulp profile. The window is in pixels of the upscaled image.
SCALE = 2
WINDOW = 101
K = 0.15
DYNAMIC_RANGE = 128.0

# Automatic speck limit, in black pixels per megapixel of the upscaled page.
# Kept below the i-dots of small print: about 4 px on a 1300 px wide scan and
# 26 px on a 3500 px wide one. Assumes the image is a full page, not a crop.
SPECK_PER_MEGAPIXEL = 0.4

CRATE = Path(__file__).resolve().parent / "sauvola_rust"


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


def _threshold(gray: Image.Image) -> Image.Image:
    """Return 255 where I < mean * (1 + K * (std / R - 1)), otherwise 0."""
    source = gray.tobytes()
    output = ctypes.create_string_buffer(len(source))
    status = _kernel()(source, len(source), output, len(source),
                       *gray.size, WINDOW, K, DYNAMIC_RANGE)
    if status:
        raise RuntimeError(f"Rust Sauvola failed (status {status})")
    return Image.frombytes("L", gray.size, output.raw)


def sauvola_mask(gray: Image.Image, polarity: str = "normal") -> Image.Image:
    """Return an ink mask (255 = ink). Auto also handles light text on dark areas."""
    if gray.mode != "L":
        raise ValueError("Expected an 8-bit grayscale (L) image")
    if polarity not in ("auto", "normal"):
        raise ValueError(f"Unknown polarity: {polarity}")
    mask = _threshold(gray)
    low, high = gray.getextrema()
    if polarity == "normal" or low >= 125 or high - low < 64:
        return mask
    # Reverse only where about 60% of the surrounding window is dark.
    radius = min(WINDOW // 2, max(gray.size))
    dark = gray.point([255 if v < 125 else 0 for v in range(256)])
    votes = dark.filter(ImageFilter.BoxBlur(radius))
    reverse = votes.point([255 if v >= 153 else 0 for v in range(256)])
    bounds = reverse.getbbox()
    if bounds:
        # Include the full threshold neighborhood to avoid a crop-edge seam.
        left, top, right, bottom = bounds
        r = WINDOW // 2
        box = (max(0, left - r), max(0, top - r),
               min(gray.width, right + r), min(gray.height, bottom + r))
        light = _threshold(ImageOps.invert(gray.crop(box)))
        mask.paste(ImageOps.invert(light), box, reverse.crop(box))
    return mask


def binarize(image: Image.Image, polarity: str = "normal") -> Image.Image:
    """Return a 2x, 1-bit image with black ink on white paper."""
    gray = image.convert("RGB").convert("L")
    size = (gray.width * SCALE, gray.height * SCALE)
    mask = sauvola_mask(gray.resize(size, Image.Resampling.LANCZOS), polarity)
    return ImageOps.invert(mask).convert("1", dither=Image.Dither.NONE)


def parse_despeckle(value: str) -> str | int:
    """Accept auto or a positive pixel count."""
    if value == "auto":
        return value
    if value.isdecimal() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError("use auto or a positive number of pixels")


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
            levels: str | None = None, speck_limit: str | int | None = None) -> Path:
    """Binarize one page and save it as <stem>-sauvola[-levels][-despeckle].png."""
    source = source.resolve(strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("-levels" if levels else "") + ("-despeckle" if speck_limit else "")
    output = output_dir / f"{source.stem}-sauvola{suffix}.png"
    if output.resolve() == source:
        raise ValueError("Output must not replace the source image")
    with TemporaryDirectory(dir=output_dir) as work:
        page = page_levels.enhance(source, Path(work), levels) if levels else source
        with Image.open(source) as original:
            dpi = original.info.get("dpi")
        with Image.open(page) as image:
            result = binarize(ImageOps.exif_transpose(image), polarity)
    if speck_limit:
        result, limit, removed = despeckle(result, speck_limit)
        print(f"{source.name}: --despeckle {limit} (removed {removed} marks)")
    # Keep the physical page size: twice the pixels at twice the resolution.
    options = {"dpi": tuple(float(v) * SCALE for v in dpi)} if dpi else {}
    result.save(output, **options)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Single-page scan")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp"),
                        help="Destination for <stem>-sauvola*.png (default: tmp/)")
    parser.add_argument("--polarity", choices=("normal", "auto"), default="normal",
                        help="normal (default) is plain Sauvola everywhere; auto handles "
                             "light-on-dark text but can lose dark text in shadows")
    parser.add_argument("--levels", metavar="auto|BLACK%,WHITE%",
                        help="Even out lighting and stretch contrast before Sauvola: "
                             "auto or percentages, e.g. 30%%,98%% (default: off)")
    parser.add_argument("--despeckle", type=parse_despeckle, metavar="auto|PIXELS",
                        help="Remove marks up to this many output pixels after Sauvola; "
                             "auto scales with image size (default: off)")
    args = parser.parse_args()
    try:
        print(enhance(args.source, args.output_dir, args.polarity,
                      args.levels, args.despeckle))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
