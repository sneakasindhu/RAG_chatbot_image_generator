import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import config


def tokenize(t):
    return re.findall(r"[a-z0-9\+\#\.]+", t.lower())


def chunk_text(text, size=500, overlap=100):
    chunks = []
    for sec in [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]:
        if len(sec) <= size:
            chunks.append(sec)
        else:
            i = 0
            while i < len(sec):
                chunks.append(sec[i:i + size])
                i += size - overlap
    return chunks


class Retriever:
    """Hybrid search: BM25 keywords + semantic embeddings."""

    def __init__(self, text):
        self.chunks = chunk_text(text)
        self.bm25 = BM25Okapi([tokenize(c) for c in self.chunks])
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self.emb = self.embedder.encode(self.chunks, normalize_embeddings=True, show_progress_bar=False)

    @staticmethod
    def _norm(x):
        r = x.max() - x.min()
        return (x - x.min()) / r if r > 0 else np.zeros_like(x)

    def search(self, query, k=config.RAG_TOP_K, alpha=0.5):
        kw = self._norm(np.array(self.bm25.get_scores(tokenize(query))))
        q = self.embedder.encode([query], normalize_embeddings=True)[0]
        sem = self._norm(self.emb @ q)
        score = alpha * sem + (1 - alpha) * kw
        top = np.argsort(score)[::-1][:k]
        return [{"text": self.chunks[i], "score": round(float(score[i]), 3)} for i in top]
