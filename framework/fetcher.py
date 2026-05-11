import requests
import trafilatura
from bs4 import BeautifulSoup
from pydantic import BaseModel
from typing import Optional
from io import BytesIO
from pathlib import Path
import PyPDF2

class FetchedContent(BaseModel):
    url: str
    title: str
    clean_text: str
    word_count: int
    fetch_method: str
    metadata: dict

class SmartFetcher:
    HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; WebMindBot/1.0)"}

    def fetch(self, url: str) -> FetchedContent:
        resp = requests.get(url, headers=self.HEADERS, timeout=15)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()

        if "application/pdf" in content_type or url.lower().endswith(".pdf"):
            return self._build_pdf(url, resp.content)

        html = resp.text

        # Strategy 1: trafilatura
        clean = trafilatura.extract(html, include_tables=True, favor_recall=True)
        if clean and len(clean) > 200:
            return self._build(url, html, clean, "trafilatura")

        # Strategy 2: BeautifulSoup fallback
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return self._build(url, html, text, "beautifulsoup")

    def _build_pdf(self, url: str, raw_bytes: bytes) -> FetchedContent:
        reader = PyPDF2.PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        title = Path(url).stem
        return self._build(url, "" if not title else title, text, "pdf")

    def _get_html(self, url: str) -> str:
        resp = requests.get(url, headers=self.HEADERS, timeout=15)
        resp.raise_for_status()
        return resp.text

    def _build(self, url, html, text, method, title=None) -> FetchedContent:
        soup = BeautifulSoup(html, "lxml")
        if not title:
            t = soup.find("title")
            title = t.get_text(strip=True) if t else url
        return FetchedContent(
            url=url, title=title, clean_text=text,
            word_count=len(text.split()),
            fetch_method=method, metadata={"chars": len(text)}
        )