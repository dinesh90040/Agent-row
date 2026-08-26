import math
import re
from typing import List, Dict, Tuple, Set

class BM25Retriever:
    """A pure-Python BM25 implementation for robust lexical scoring."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}
        self.doc_lengths: List[int] = []

    def _tokenize(self, text: str) -> List[str]:
        # Normalize text: lowercase, remove punctuation, extract alphanumeric tokens + unigrams & bigrams
        cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
        tokens = [t.strip("-") for t in cleaned.split() if len(t.strip("-")) > 1]
        return tokens

    def fit(self, documents: List[str]):
        self.corpus_size = len(documents)
        self.doc_lengths = []
        self.doc_freqs = []
        df: Dict[str, int] = {}

        for doc in documents:
            tokens = self._tokenize(doc)
            self.doc_lengths.append(len(tokens))
            frequencies: Dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.doc_freqs.append(frequencies)
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1

        self.avgdl = sum(self.doc_lengths) / max(self.corpus_size, 1)

        # Calculate IDF for each token
        self.idf = {}
        for token, freq in df.items():
            # BM25 IDF formulation
            idf_val = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[token] = max(idf_val, 0.1)

    def get_scores(self, query: str) -> List[float]:
        query_tokens = self._tokenize(query)
        scores = [0.0] * self.corpus_size

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]
            for idx, doc_freq in enumerate(self.doc_freqs):
                freq = doc_freq.get(token, 0)
                if freq == 0:
                    continue
                doc_len = self.doc_lengths[idx]
                numerator = freq * (self.k1 + 1.0)
                denominator = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / max(self.avgdl, 1.0)))
                scores[idx] += idf_val * (numerator / denominator)

        return scores
