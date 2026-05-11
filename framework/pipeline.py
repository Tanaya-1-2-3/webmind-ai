import time
from .fetcher import SmartFetcher
from .file_fetcher import FileFetcher
from .extractor import LLMExtractor
from .summariser import MultiStrategySummariser
from .qa_engine import RAGQAEngine

class WebMindPipeline:
    def __init__(self):
        self.fetcher = SmartFetcher()
        self.file_fetcher = FileFetcher()
        self.extractor = LLMExtractor()
        self.summariser = MultiStrategySummariser()
        self.qa_engine = RAGQAEngine()
        self._current_content = None

    def load_url(self, url: str) -> dict:
        t0 = time.time()
        content = self.fetcher.fetch(url)
        self._current_content = content
        self.qa_engine.index_content(content.clean_text)
        return {
            "title": content.title,
            "source": url,
            "word_count": content.word_count,
            "fetch_method": content.fetch_method,
            "fetch_time_s": round(time.time() - t0, 2)
        }

    def load_file(self, filename: str, data: bytes) -> dict:
        t0 = time.time()
        content = self.file_fetcher.fetch(filename, data)
        self._current_content = content
        self.qa_engine.index_content(content.clean_text)
        return {
            "title": content.title,
            "source": filename,
            "word_count": content.word_count,
            "fetch_method": content.fetch_method,
            "fetch_time_s": round(time.time() - t0, 2)
        }

    def extract(self, schema): 
        self._check(); return self.extractor.extract(self._current_content.clean_text, schema)

    def summarise(self, strategy="hierarchical", query=None, length="medium"):
        self._check(); return self.summariser.summarise(self._current_content.clean_text, strategy, query, length)

    def ask(self, question: str):
        self._check(); return self.qa_engine.answer(question)

    def _check(self):
        if not self._current_content:
            raise RuntimeError("Call load_url() first")