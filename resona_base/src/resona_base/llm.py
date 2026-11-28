import os
from typing import Iterator

from llama_cpp import Llama

from .util import _SENTENCE_BOUNDARY

_LLM_PATH = os.environ.get("RESONA_LLM_PATH")
_LLM_REPO = "bartowski/Llama-3.2-3B-Instruct-GGUF"
_LLM_FILENAME = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"

_SYSTEM_PROMPT = (
    "You are a warm, concise voice companion. Reply in 1-3 natural spoken "
    "sentences - no markdown, no lists, nothing that isn't meant to be said "
    "out loud."
)
# English-only for now; the spec's "reply in the user's language" clause
# comes back once M6's Hindi/Hinglish data work starts.

_llm: Llama | None = None


def _get_llm() -> Llama:
    global _llm
    if _llm is None:
        # GGUF files from modern conversions embed their own chat template,
        # which llama-cpp-python reads automatically - no chat_format needed.
        kwargs = dict(n_gpu_layers=-1, n_ctx=4096, verbose=False)
        if _LLM_PATH:
            _llm = Llama(model_path=_LLM_PATH, **kwargs)
        else:
            _llm = Llama.from_pretrained(repo_id=_LLM_REPO, filename=_LLM_FILENAME, **kwargs)
    return _llm


def generate(messages: list[dict]) -> Iterator[str]:
    llm = _get_llm()
    full_messages = [{"role": "system", "content": _SYSTEM_PROMPT}, *messages]
    stream = llm.create_chat_completion(messages=full_messages, stream=True)

    buffer = ""
    for chunk in stream:
        delta = chunk["choices"][0]["delta"].get("content")
        if not delta:
            continue
        buffer += delta
        while (match := _SENTENCE_BOUNDARY.search(buffer)) is not None:
            sentence, buffer = buffer[: match.start()], buffer[match.end() :]
            yield sentence
    if buffer.strip():
        yield buffer.strip()
