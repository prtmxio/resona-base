import time

from resona_base import generate

PROMPTS = [
    "Hey, what's a good name for a friendly voice assistant?",
    "Nice - can you remind me what you just suggested?",
]


def main() -> None:
    messages: list[dict] = []
    for prompt in PROMPTS:
        print(f"user: {prompt}")
        messages.append({"role": "user", "content": prompt})

        reply_parts = []
        t0 = time.perf_counter()
        for sentence in generate(messages):
            elapsed = (time.perf_counter() - t0) * 1000
            print(f"  [{elapsed:.0f}ms] {sentence}")
            reply_parts.append(sentence)
        messages.append({"role": "assistant", "content": " ".join(reply_parts)})
        print()


if __name__ == "__main__":
    main()
