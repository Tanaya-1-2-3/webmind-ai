import tiktoken
from typing import List

class SemanticChunker:
    def __init__(self, max_tokens: int = 1500, overlap_tokens: int = 150):
        self.max_tokens = max_tokens
        self.overlap = overlap_tokens
        self.enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.enc.encode(text))

    def chunk(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks, current, current_tokens = [], [], 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)
            if current_tokens + para_tokens > self.max_tokens and current:
                chunks.append("\n\n".join(current))
                current = current[-1:]
                current_tokens = self.count_tokens(current[0]) if current else 0
            current.append(para)
            current_tokens += para_tokens

        if current:
            chunks.append("\n\n".join(current))
        return chunks