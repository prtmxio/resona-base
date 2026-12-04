import re

_CLAUSE = re.compile(r"(?<=[,;:।॥])\s+")


def _by_words(piece: str, target_chars: int, min_words: int) -> list[str]:
    groups: list[str] = []
    cur: list[str] = []
    for word in piece.split():
        cur.append(word)
        if len(" ".join(cur)) >= target_chars and len(cur) >= min_words:
            groups.append(" ".join(cur))
            cur = []
    if cur:
        if groups and len(cur) < min_words:
            groups[-1] = f"{groups[-1]} {' '.join(cur)}"
        else:
            groups.append(" ".join(cur))
    return groups


def chunk(sentence: str, target_chars: int, min_words: int = 6, max_chars: int = 240) -> list[str]:
    # one TTS draw cannot hold a very long run-on (counting, lists without commas), so past max_chars it is cut on words
    pieces = []
    for piece in _CLAUSE.split(" ".join(sentence.split())):
        pieces.extend(_by_words(piece, target_chars, min_words) if len(piece) > max_chars else [piece])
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
