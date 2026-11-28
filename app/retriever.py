from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data" / "docs"
WORD = re.compile(r"[a-z0-9]+")


@dataclass
class Chunk:
    id: str
    source: str
    text: str


class Retriever:
    def __init__(self, docs_dir: Path = DATA_DIR, size: int = 500, overlap: int = 80):
        self.chunks: list[Chunk] = []
        for p in sorted(docs_dir.glob("*.md")):
            text = re.sub(r"\s+", " ", p.read_text(encoding="utf-8")).strip()
            i, j, n = 0, 0, len(text)
            while i < n:
                self.chunks.append(Chunk(f"{p.stem}:{j}", p.name, text[i : i + size]))
                j += 1
                if i + size >= n:
                    break
                i += size - overlap
        self._tok = [[w for w in WORD.findall(c.text.lower())] for c in self.chunks]
        self._n = len(self._tok)
        self._df: dict[str, int] = {}
        for t in self._tok:
            for w in set(t):
                self._df[w] = self._df.get(w, 0) + 1

    def search(self, query: str, k: int = 2) -> list[dict]:
        q = WORD.findall(query.lower())
        if not q or not self.chunks:
            return []
        avg = sum(len(t) for t in self._tok) / max(self._n, 1)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for i, toks in enumerate(self._tok):
            dl, s = len(toks), 0.0
            for term in q:
                tf = toks.count(term)
                if not tf:
                    continue
                idf = math.log(
                    1
                    + (self._n - self._df.get(term, 0) + 0.5)
                    / (self._df.get(term, 0) + 0.5)
                )
                s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [
            {
                "id": self.chunks[i].id,
                "source": self.chunks[i].source,
                "text": self.chunks[i].text,
            }
            for _, i in scored[:k]
        ]


retriever = Retriever()
