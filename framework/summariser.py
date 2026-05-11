import os
from groq import Groq
from dotenv import load_dotenv
from .chunker import SemanticChunker

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are WebMind Summariser. Create clear, accurate summaries.
Never add information not in the source."""

class MultiStrategySummariser:
    def __init__(self):
        self.chunker = SemanticChunker(max_tokens=4000)

    def summarise(self, text: str, strategy="hierarchical", query=None, length="medium") -> dict:
        length_guide = {"short": "2-3 sentences", "medium": "150-200 words", "long": "300-400 words"}[length]

        if strategy == "abstractive" or len(text.split()) < 800:
            summary = self._abstractive(text, length_guide)
        elif strategy == "hierarchical":
            summary = self._hierarchical(text, length_guide)
        else:
            summary = self._query_focused(text, query, length_guide)

        return {
            "summary": summary,
            "strategy": strategy,
            "source_words": len(text.split()),
            "summary_words": len(summary.split()),
            "compression_ratio": round(len(text.split()) / max(len(summary.split()), 1), 1)
        }

    def _call(self, prompt: str, max_tokens=800) -> str:
        # ← Groq is called here
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content

    def _abstractive(self, text, length):
        return self._call(f"Summarise in {length}:\n\n{text[:6000]}")

    def _hierarchical(self, text, length):
        chunks = self.chunker.chunk(text)
        if len(chunks) == 1:
            return self._abstractive(text, length)
        chunk_summaries = [self._call(f"Summarise in 2 sentences:\n\n{c}") for c in chunks[:5]]
        combined = "\n\n".join(chunk_summaries)
        return self._call(f"Synthesise into {length}:\n\n{combined}")

    def _query_focused(self, text, query, length):
        return self._call(f"Focus on: '{query}'\nSummarise in {length}:\n\n{text[:6000]}")