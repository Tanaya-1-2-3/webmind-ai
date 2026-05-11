# ← GROQ IS USED HERE in this file
import os
import json
from groq import Groq
from dotenv import load_dotenv
from .chunker import SemanticChunker
from typing import Dict, Any

load_dotenv()

# ← THIS is where Groq client is created
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are WebMind Extractor. Extract information matching the given JSON schema.
Return ONLY valid JSON. Use null for missing fields. Never hallucinate."""

class LLMExtractor:
    def __init__(self):
        self.chunker = SemanticChunker(max_tokens=3000)

    def extract(self, content: str, schema: Dict[str, Any]) -> Dict:
        chunks = self.chunker.chunk(content)
        if len(chunks) == 1:
            return self._extract_chunk(chunks[0], schema)
        partial = [self._extract_chunk(c, schema) for c in chunks[:4]]
        return self._merge(partial, schema)

    def _extract_chunk(self, text: str, schema: Dict) -> Dict:
        prompt = f"Extract from this content.\n\nSCHEMA:\n{json.dumps(schema, indent=2)}\n\nCONTENT:\n{text}\n\nReturn only valid JSON."

        # ← THIS is where Groq API is called
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(raw)
        except:
            return {}

    def _merge(self, results: list, schema: Dict) -> Dict:
        prompt = f"Merge these partial extractions into one JSON.\nSchema: {json.dumps(schema)}\nPartials: {json.dumps(results)}"
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        raw = response.choices[0].message.content.strip().replace("```json","").replace("```","")
        try:
            return json.loads(raw)
        except:
            return results[0] if results else {}