"""Render the checked export for in-browser inspection."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
from threading import Lock

import pypdfium2 as pdfium

from pdf_forms import PdfFormError


_PDFIUM = Lock()


def preview_page(path: Path, number: int) -> bytes:
    """Render just one page at a bounded size, including interactive field appearances."""
    try:
        with _PDFIUM, pdfium.PdfDocument(path) as document:
            document.init_forms()
            if not 1 <= number <= len(document):
                raise PdfFormError("Choose a page in this PDF.")
            with closing(document[number - 1]) as page:
                scale = min(2, 1600 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    output = BytesIO()
                    bitmap.to_pil().save(output, format="PNG")
                    return output.getvalue()
    except (OSError, ValueError, ZeroDivisionError, pdfium.PdfiumError) as exc:
        raise PdfFormError("The preview could not be rendered. Open the downloaded PDF to inspect it.") from exc
