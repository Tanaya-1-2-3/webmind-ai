from io import BytesIO
from pathlib import Path

from PIL import Image
import PyPDF2
from pydantic import BaseModel

from .fetcher import FetchedContent

try:
    import pytesseract
except ImportError:
    pytesseract = None


class FileFetcher:
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif"}
    TEXT_EXTENSIONS = {".txt", ".md"}

    def fetch(self, filename: str, data: bytes) -> FetchedContent:
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return self._fetch_pdf(filename, data)
        if ext in self.IMAGE_EXTENSIONS:
            return self._fetch_image(filename, data)
        if ext in self.TEXT_EXTENSIONS:
            return self._fetch_text(filename, data)
        raise ValueError(f"Unsupported upload type: {ext}. Use PDF, PNG, JPG, JPEG, BMP, TIFF, TXT, or MD.")

    def _fetch_pdf(self, filename: str, data: bytes) -> FetchedContent:
        reader = PyPDF2.PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        title = Path(filename).stem
        return self._build(filename, title, text, "pdf")

    def _fetch_image(self, filename: str, data: bytes) -> FetchedContent:
        if pytesseract is None:
            raise RuntimeError("pytesseract is required for image extraction. Install python-pytesseract and the Tesseract OCR binary.")
        image = Image.open(BytesIO(data))
        text = pytesseract.image_to_string(image).strip()
        title = Path(filename).stem
        return self._build(filename, title, text, "image")

    def _fetch_text(self, filename: str, data: bytes) -> FetchedContent:
        text = data.decode("utf-8", errors="replace").strip()
        title = Path(filename).stem
        return self._build(filename, title, text, "text")

    def _build(self, source: str, title: str, text: str, method: str) -> FetchedContent:
        return FetchedContent(
            url=source,
            title=title,
            clean_text=text,
            word_count=len(text.split()),
            fetch_method=method,
            metadata={"chars": len(text), "source": "file", "filename": source}
        )
