import re

_CLAUSE = re.compile(r"(?<=[,;:।॥])\s+")


def chunk(sentence: str, target_chars: int, min_words: int = 6) -> list[str]:
    pieces = _CLAUSE.split(" ".join(sentence.split()))
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        cur = f"{cur} {piece}" if cur else piece
        if len(cur) >= target_chars and len(cur.split()) >= min_words:
            chunks.append(cur)
            cur = ""
    if cur:
        if chunks and len(cur.split()) < min_words:
            chunks[-1] = f"{chunks[-1]} {cur}"
        else:
            chunks.append(cur)
    return chunks
