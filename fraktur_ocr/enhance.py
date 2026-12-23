"""Enhance a scanned page for reading using ImageMagick 7 (no OCR)."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


DEFAULT_LEVELS = "30%,98%"


def parse_levels(value: str) -> str:
    """Accept auto or an ordered pair of percentages, never ImageMagick flags."""
    if value == "auto":
        return value
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)%,([0-9]+(?:\.[0-9]+)?)%", value)
    if match and 0 <= float(match[1]) < float(match[2]) <= 100:
        return value
    raise ValueError("use auto or two increasing percentages, e.g. 30%,98%")


def adaptive_levels(pixels: bytes) -> str:
    """Estimate levels from normalized 8-bit gray pixels, before contrast stretching."""
    counts = Counter(pixels)
    nonwhite = len(pixels) - counts[255]
    # Do not stretch noise on blank, sparse or nearly uniform pages.
    if not pixels or nonwhite * 100 <= len(pixels):
        return DEFAULT_LEVELS

    def percentile(total: int, percent: int) -> int:
        cumulative = 0
        for tone in range(256):
            cumulative += counts[tone]
            if cumulative * 100 >= total * percent:
                return tone
        raise ValueError("Incomplete histogram")

    # Ignore isolated dark specks. Exclude saturated paper from the white
    # estimate: division by the background pushes much of the page to 255.
    black = percentile(len(pixels), 1)
    white = percentile(nonwhite, 95)
    if white - black < 32:
        return DEFAULT_LEVELS
    # Limit clipping of faded print and illustration highlights.
    low = min(50, black * 100 / 255)
    high = max(94, white * 100 / 255)
    return f"{low:.2f}%,{high:.2f}%"


def enhance(source: Path, output_dir: Path, levels: str = "auto") -> Path:
    """Normalize uneven illumination and save a full-resolution grayscale PNG."""
    levels = parse_levels(levels)
    source = source.resolve(strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{source.stem}-levels.png"
    if output.resolve() == source:
        raise ValueError("Output must not replace the source image")

    size = subprocess.check_output(
        ["magick", "identify", "-format", "%wx%h", source], text=True
    ).strip()
    with TemporaryDirectory(dir=output_dir) as work:
        background = Path(work) / "background.png"
        result = Path(work) / "result.png"
        # Estimate paper brightness at low resolution, then restore the exact size.
        subprocess.run([
            "magick", source, "-colorspace", "Gray", "-resize", "10%",
            "-blur", "0x5", "-resize", f"{size}!", "-depth", "8", background,
        ], check=True)
        # Divide by local brightness before stretching contrast. Keep antialiasing.
        normalized = [
            "magick", source, "-colorspace", "Gray", background,
            "-compose", "DivideSrc", "-composite",
        ]
        if levels == "auto":
            pixels = subprocess.check_output([*normalized, "-depth", "8", "gray:-"])
            levels = adaptive_levels(pixels)
            mode = "fallback" if levels == DEFAULT_LEVELS else "auto"
        else:
            mode = "fixed"
        print(f"{source.name}: --levels {levels} ({mode})")
        # Apply levels to the full-precision composite, not the 8-bit sample.
        subprocess.run([*normalized, "-level", levels, "-depth", "8", result], check=True)
        result.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Single-page scan")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp"),
                        help="Destination for <stem>-levels.png (default: tmp/)")
    parser.add_argument("--levels", default="auto",
                        help="auto (default) or black,white percentages, e.g. 30%%,98%%")
    args = parser.parse_args()
    try:
        print(enhance(args.source, args.output_dir, args.levels))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
