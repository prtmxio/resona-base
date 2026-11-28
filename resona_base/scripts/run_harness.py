import argparse
import queue
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

from audio_device import select_audio_device
from resona_base import VoiceProfile, generate, is_turn_complete, synthesize, transcribe

PROFILES_DIR = Path("profiles")
SR = 16000
CHUNK_S = 0.2
MIN_RECORD_S = 1.0
MAX_RECORD_S = 20.0
TTS_SR = 24000


def _player(q: "queue.Queue[np.ndarray]") -> None:
    stream = sd.OutputStream(samplerate=TTS_SR, channels=1, dtype="float32")
    stream.start()
    while True:
        stream.write(q.get())  # blocks until the device drains this chunk
        q.task_done()


def _record_turn() -> np.ndarray:
    print("  listening...")
    chunks: list[np.ndarray] = []
    recorded_s = 0.0
    while recorded_s < MAX_RECORD_S:
        chunk = sd.rec(int(CHUNK_S * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        chunks.append(chunk[:, 0])  # (T, 1) -> (T,)
        recorded_s += CHUNK_S

        buffer = np.concatenate(chunks)
        if recorded_s >= MIN_RECORD_S and is_turn_complete(buffer, SR):
            break
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 sequential harness: mic -> turn -> asr -> llm -> tts -> speaker")
    parser.add_argument("--voice", default="jo", help="profile name under profiles/ (e.g. jo)")
    args = parser.parse_args()
    select_audio_device()

    profile = VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt")
    messages: list[dict] = []
    # sentence N plays while sentence N+1 is being generated and synthesized
    playback: "queue.Queue[np.ndarray]" = queue.Queue()
    threading.Thread(target=_player, args=(playback,), daemon=True).start()

    print("Ctrl+C to stop. Speak after 'listening...'.\n")
    while True:
        try:
            t0 = time.perf_counter()
            audio = _record_turn()
            t_record = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            text = transcribe(audio, SR)
            t_asr = (time.perf_counter() - t0) * 1000
            print(f'  you: "{text}"  (record {t_record:.0f}ms, asr {t_asr:.0f}ms)')
            if not text.strip():
                continue
            messages.append({"role": "user", "content": text})

            reply_parts = []
            t0 = time.perf_counter()
            for sentence in generate(messages):
                t_llm = (time.perf_counter() - t0) * 1000
                reply_parts.append(sentence)
                print(f"  [{t_llm:.0f}ms] {sentence}")

                t1 = time.perf_counter()
                try:
                    for audio_chunk in synthesize(sentence, profile):
                        t_tts = (time.perf_counter() - t1) * 1000
                        print(f"    tts {t_tts:.0f}ms -> playing {len(audio_chunk) / TTS_SR:.1f}s")
                        playback.put(audio_chunk)
                except ValueError:
                    print("    tts skipped (no usable draw)")
                t0 = time.perf_counter()
            playback.join()  # don't open the mic while the reply is still playing
            messages.append({"role": "assistant", "content": " ".join(reply_parts)})
            print()
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
