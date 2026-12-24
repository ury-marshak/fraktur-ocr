"""Discover batch inputs without keeping documents open between pages."""
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pypdfium2 as pdfium
from PIL import Image


_EXTENSIONS = {'.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def _png(image: Image.Image, directory: Path, page_number: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, prefix=f'page-{page_number}-', suffix='.png',
                            delete=False) as output:
        path = Path(output.name)
        try:
            image.save(output, format='PNG')
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return path


@dataclass(frozen=True)
class Page:
    source: Path
    page_number: int = 1
    error: str | None = None
    _extract_tiff: bool = False

    def materialize(self, directory: Path, dpi: int) -> Path:
        """Return the original image or write just this page into caller-owned storage."""
        if self.error is not None:
            raise ValueError(self.error)
        index = self.page_number - 1
        if self.source.suffix.lower() == '.pdf':
            if dpi <= 0:
                raise ValueError('PDF rendering requires a positive DPI')
            with pdfium.PdfDocument(self.source) as document, closing(document[index]) as page:
                with closing(page.render(scale=dpi / 72)) as bitmap, bitmap.to_pil() as image:
                    return _png(image, directory, self.page_number)
        if self._extract_tiff:
            # A stream avoids Pillow's TIFF mmap path, which uses the EXIF-adjusted
            # dimensions even when orientation is disabled before decoding.
            with self.source.open('rb') as stream, Image.open(stream) as image:
                image.seek(index)
                image.getexif()[274] = 1
                with image.copy() as frame:
                    frame.info.clear()
                    if frame.mode not in ('1', 'L', 'LA', 'P', 'RGB', 'RGBA', 'I;16'):
                        with frame.convert('RGB') as rgb:
                            return _png(rgb, directory, self.page_number)
                    return _png(frame, directory, self.page_number)
        return self.source


def _pages(path: Path) -> Iterator[Page]:
    extract = False
    if path.suffix.lower() == '.pdf':
        with pdfium.PdfDocument(path) as document:
            count = len(document)
    else:
        with Image.open(path, formats=('JPEG', 'PNG', 'TIFF')) as image:
            count = image.n_frames if image.format == 'TIFF' else 1
            extract = count > 1 or (image.format == 'TIFF' and image.getexif().get(274, 1) != 1)
    if not count:
        raise ValueError('No pages found')
    for number in range(1, count + 1):
        yield Page(path, number, _extract_tiff=extract)


def discover(inputs: list[Path], exclude: Path | None = None) -> Iterator[Page]:
    """Visit roots in input order and directory entries in lexical order."""
    excluded = exclude.resolve() if exclude is not None else None
    seen = set()

    def visit(path: Path, explicit: bool = False) -> Iterator[Page]:
        try:
            path = path.resolve()
            if path in seen or (excluded is not None and path.is_relative_to(excluded)):
                return
            seen.add(path)
            if path.is_dir():
                if path.name.startswith('.'):
                    return
                for child in sorted(path.iterdir()):
                    if not child.name.startswith('.'):
                        yield from visit(child)
            elif path.suffix.lower() in _EXTENSIONS or explicit:
                if not path.is_file():
                    raise FileNotFoundError(f'Not a regular file: {path}')
                if path.suffix.lower() not in _EXTENSIONS:
                    raise ValueError(f'Unsupported input: {path}')
                yield from _pages(path)
        except Exception as exc:
            yield Page(path.absolute(), error=f'{type(exc).__name__}: {exc}')

    for root in inputs:
        yield from visit(root, explicit=True)
