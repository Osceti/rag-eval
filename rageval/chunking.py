"""Splits transcripts into chunks.

Input: one .txt per speaker, one line per cue:
    00:00:12 Last year I turned forty-three...

Each chunk keeps the timestamp of every line, not just its start time.
That's the fix for Q12 (the answer said 00:00:00 because it only had the chunk start).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_CUE = re.compile(r"^\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+(.*\S)\s*$")


def to_seconds(ts: str) -> int:
    parts = [int(p) for p in ts.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return h * 3600 + m * 60 + s


def to_ts(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


@dataclass
class Cue:
    start: int
    text: str


@dataclass
class Chunk:
    id: str
    speaker: str
    start: int
    cues: list[Cue] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.cues)

    @property
    def ts(self) -> str:
        return to_ts(self.start)

    def cue_for(self, needle_tokens: set[str]) -> Cue:
        """Line of the chunk that best matches a claim (for a more precise timestamp)."""
        from .text import tokens

        return max(self.cues, key=lambda c: len(needle_tokens & set(tokens(c.text))))


def read_transcript(path: Path) -> list[Cue]:
    cues = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _CUE.match(line)
        if m:
            cues.append(Cue(to_seconds(m.group(1)), m.group(2)))
        elif line.strip() and cues:  # continuation line
            cues[-1].text += " " + line.strip()
    return cues


def chunk_cues(speaker: str, cues: list[Cue], max_words: int = 180, overlap_cues: int = 1) -> list[Chunk]:
    """Groups whole lines until ~max_words, with overlap_cues lines of overlap."""
    chunks: list[Chunk] = []
    i = 0
    while i < len(cues):
        window: list[Cue] = []
        words = 0
        j = i
        while j < len(cues) and (words < max_words or not window):
            window.append(cues[j])
            words += len(cues[j].text.split())
            j += 1
        chunks.append(Chunk(f"{speaker}#{len(chunks)}", speaker, window[0].start, window))
        if j >= len(cues):
            break
        i = max(i + 1, j - overlap_cues)
    return chunks


def load_corpus(folder: str | Path, max_words: int = 180, overlap_cues: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.txt")):
        speaker = path.stem.replace("_", " ")
        chunks.extend(chunk_cues(speaker, read_transcript(path), max_words, overlap_cues))
    if not chunks:
        raise FileNotFoundError(f"No timestamped .txt transcripts found in {folder}")
    return chunks
