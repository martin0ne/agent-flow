"""Lexical BM25 retrieval with file:line provenance — pure stdlib.

In-memory index over a folder of text documents. Small corpora by design:
agent-flow targets project/client document sets, not large knowledge bases.
"""

import math
import os
import re
import unicodedata

DEFAULT_EXTS = {".md", ".txt", ".rst", ".csv", ".org", ".adoc"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
MAX_FILE_BYTES = 2 * 1024 * 1024
CHUNK_MAX_LINES = 50
CHUNK_MAX_WORDS = 450
PREFIX_MIN = 5  # min shared prefix for inflection-tolerant matching

WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    text = unicodedata.normalize("NFC", text.lower())
    return [t for t in WORD_RE.findall(text) if len(t) >= 2]


def collect_files(folder, exts=None):
    exts = exts or DEFAULT_EXTS
    out = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in sorted(names):
            if name.startswith("."):
                continue
            if os.path.splitext(name)[1].lower() not in exts:
                continue
            path = os.path.join(root, name)
            try:
                if os.path.getsize(path) > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            out.append(os.path.relpath(path, folder))
    return out


def chunk_file(folder, relpath):
    """Split at markdown headings / size limits → (start_line, end_line, text)."""
    try:
        with open(os.path.join(folder, relpath), encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    chunks, buf, words, start = [], [], 0, 1
    for i, line in enumerate(lines, start=1):
        if buf and (line.startswith("#") or len(buf) >= CHUNK_MAX_LINES or words >= CHUNK_MAX_WORDS):
            text = "\n".join(buf).strip()
            if text:
                chunks.append((start, i - 1, text))
            buf, words, start = [], 0, i
        buf.append(line)
        words += len(line.split())
    text = "\n".join(buf).strip()
    if text:
        chunks.append((start, len(lines), text))
    return chunks


class Index:
    def __init__(self, folder, exts=None):
        self.folder = folder
        self.chunks = []  # {"file", "start", "end", "text", "len", "tf"}
        self.df = {}
        for relpath in collect_files(folder, exts):
            for start, end, text in chunk_file(folder, relpath):
                tokens = tokenize(text)
                if not tokens:
                    continue
                tf = {}
                for t in tokens:
                    tf[t] = tf.get(t, 0) + 1
                for t in tf:
                    self.df[t] = self.df.get(t, 0) + 1
                self.chunks.append({"file": relpath, "start": start, "end": end,
                                    "text": text, "len": len(tokens), "tf": tf})
        n = len(self.chunks)
        self.avgdl = (sum(c["len"] for c in self.chunks) / n) if n else 0.0

    def _expand(self, q):
        """Exact match, or bidirectional prefix match ≥ PREFIX_MIN chars
        (cheap inflection tolerance for morphology-rich languages like Polish)."""
        if len(q) < PREFIX_MIN:
            return {q} if q in self.df else set()
        return {t for t in self.df
                if t == q or (len(t) >= PREFIX_MIN and (t.startswith(q) or q.startswith(t)))}

    def search(self, query, k=5, k1=1.5, b=0.75):
        n = len(self.chunks)
        if not n:
            return []
        scores = [0.0] * n
        for q in set(tokenize(query)):
            terms = self._expand(q)
            if not terms:
                continue
            group_df = sum(1 for c in self.chunks if any(t in c["tf"] for t in terms))
            if not group_df:
                continue
            idf = math.log((n - group_df + 0.5) / (group_df + 0.5) + 1.0)
            for i, c in enumerate(self.chunks):
                tf = sum(c["tf"].get(t, 0) for t in terms)
                if tf:
                    scores[i] += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * c["len"] / self.avgdl))
        ranked = sorted(((s, i) for i, s in enumerate(scores) if s > 0), reverse=True)
        return [(round(s, 3), self.chunks[i]) for s, i in ranked[:k]]
