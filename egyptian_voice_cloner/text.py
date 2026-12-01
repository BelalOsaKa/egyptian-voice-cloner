"""Split a script into chunks the model reads well, keeping the writer's pauses.

The model sounds best on 5-25 words at a time. Sentences are grouped up to that size, with a
short pause between chunks; "..." is a hard break with a medium pause (it is not read out), and
a blank line between paragraphs gives a breath-length pause.
"""
import re
from dataclasses import dataclass
from typing import List

_SENT_END = re.compile(r"(?<=[.!?؟])\s+|\n")
_SOFT = re.compile(r"(?<=[،,؛;:])\s+")
_ELLIPSIS = re.compile(r"\s*(?:\.{3,}|…)\s*")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    text: str
    pause_after: float  # seconds of silence after this chunk


def _split_long(sentence: str, max_words: int) -> List[str]:
    """A sentence longer than max_words: cut at commas first, then every max_words words."""
    if len(sentence.split()) <= max_words:
        return [sentence]
    out, cur = [], ""
    for part in _SOFT.split(sentence):
        if cur and len((cur + " " + part).split()) > max_words:
            out.append(cur)
            cur = part
        else:
            cur = f"{cur} {part}".strip()
    if cur:
        out.append(cur)
    final = []
    for p in out:
        words = p.split()
        final += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return final


def _group(sentences: List[str], max_words: int, pause: float) -> List[Chunk]:
    """Join consecutive sentences until a chunk would pass max_words."""
    out: List[Chunk] = []
    group, gwords = "", 0
    for s in sentences:
        n = len(s.split())
        if group and gwords + n > max_words:
            out.append(Chunk(group, pause))
            group, gwords = s, n
        else:
            group, gwords = f"{group} {s}".strip(), gwords + n
    if group:
        out.append(Chunk(group, pause))
    return out


def chunk_script(text: str, max_words: int = 25, sentence_pause: float = 0.28,
                 paragraph_pause: float = 0.7, ellipsis_pause: float = 0.45) -> List[Chunk]:
    text = text.replace("\r\n", "\n").strip()
    chunks: List[Chunk] = []
    for para in _PARAGRAPH.split(text):
        para_chunks: List[Chunk] = []
        for segment in _ELLIPSIS.split(para.strip()):
            sentences = []
            for s in _SENT_END.split(segment):
                if s.strip():
                    sentences += _split_long(s.strip(), max_words)
            seg_chunks = _group(sentences, max_words, sentence_pause)
            if seg_chunks:
                seg_chunks[-1].pause_after = ellipsis_pause
                para_chunks += seg_chunks
        if para_chunks:
            para_chunks[-1].pause_after = paragraph_pause
            chunks += para_chunks
    if chunks:
        chunks[-1].pause_after = 0.0
    return chunks
