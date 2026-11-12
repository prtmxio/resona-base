import argparse
import re

from gguf import GGUFReader
from gguf.constants import TokenType

_SPEECH_TOKEN = re.compile(r"<\|speech_\d+\|>")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-tag NeuTTS <|speech_N|> tokens as USER_DEFINED in a GGUF, in place."
    )
    parser.add_argument("gguf_path")
    args = parser.parse_args()

    # Current convert_hf_to_gguf.py tags every <|...|>-shaped added token as
    # CONTROL, and llama.cpp drops CONTROL tokens when detokenizing -- so the
    # backbone generates speech codes but NeuTTS receives empty text. The stock
    # neuphonic GGUF has them USER_DEFINED; match it. token_type is a fixed-size
    # int32 array in the header, so values are patched in place via memmap.
    reader = GGUFReader(args.gguf_path, "r+")
    tokens = reader.fields["tokenizer.ggml.tokens"]
    types = reader.fields["tokenizer.ggml.token_type"]

    changed = 0
    for i, part_idx in enumerate(tokens.data):
        if _SPEECH_TOKEN.fullmatch(bytes(tokens.parts[part_idx]).decode("utf-8")):
            type_part = types.parts[types.data[i]]
            if type_part[0] != TokenType.USER_DEFINED:
                type_part[0] = TokenType.USER_DEFINED
                changed += 1
    print(f"re-tagged {changed} speech tokens as USER_DEFINED")


if __name__ == "__main__":
    main()
