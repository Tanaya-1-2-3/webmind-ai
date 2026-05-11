import os
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
from .chunker import SemanticChunker

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are WebMind QA. Answer ONLY from the provided context passages.
If the answer is not in the context, say 'This information is not available on the webpage'.
Always mention your confidence: High / Medium / Low."""

class RAGQAEngine:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunker = SemanticChunker(max_tokens=500, overlap_tokens=50)
        self.index = None
        self.chunks = []

    def index_content(self, text: str):
        self.chunks = self.chunker.chunk(text)
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype(np.float32))

    def retrieve(self, query: str, top_k=4):
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
        scores, indices = self.index.search(q_emb.astype(np.float32), top_k)
        return [(self.chunks[i], float(scores[0][j])) for j, i in enumerate(indices[0]) if i < len(self.chunks)]

    def answer(self, question: str) -> dict:
        retrieved = self.retrieve(question)
        context = "\n\n---\n\n".join([f"[Passage {i+1} | Score: {s:.3f}]\n{c}" for i, (c, s) in enumerate(retrieved)])

        # ← Groq called here
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}
            ]
        )
        return {
            "answer": response.choices[0].message.content,
            "question": question,
            "num_passages": len(retrieved),
            "retrieved_passages": [{"text": c[:200] + "...", "score": round(s, 4)} for c, s in retrieved]
        }