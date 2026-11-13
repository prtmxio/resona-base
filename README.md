# resona_base

Offline speech engine for Resona: turn detection, speech recognition, a streaming LLM, and
voice-cloned TTS with a NeuTTS Air backbone fine-tuned for Hinglish (code-mixed Hindi–English).
Built to run on a 4 GB consumer GPU (RTX 2050).

`resona_base` is the model layer. It exposes five functions and a `VoiceProfile` type.
`resona_live` (a separate repo) builds the real-time, interruptible runtime on top of them.

---

## Architecture

```
 mic ──► is_turn_complete() ──► transcribe() ──► generate() ──► synthesize() ──► speaker
         Silero VAD +            faster-whisper   llama.cpp      NeuTTS Air (LoRA v3)
         Smart Turn v3                            (streams       ├ backbone: Qwen2.5-0.5B, GGUF Q8_0
                                                   sentences)    ├ codec:    NeuCodec, 50 tokens/s → 24 kHz
                                                                 └ voice:    VoiceProfile (cached ref codes)
```

| function | model | runtime | device |
|---|---|---|---|
| `is_turn_complete(audio, sr)` | Silero VAD → `pipecat-ai/smart-turn-v3` (int8 ONNX) | onnxruntime | CPU |
| `transcribe(audio, sr, language=None)` | faster-whisper (`small` by default) | CTranslate2, int8 | CPU |
| `generate(messages)` | Llama-3.2-3B-Instruct Q4_K_M by default | llama-cpp-python | GPU |
| `enroll(ref_audio, ref_text, ref_language)` | NeuCodec encoder | PyTorch | CPU |
| `synthesize(text, profile, language)` | NeuTTS Air backbone + NeuCodec decoder | llama.cpp + PyTorch | GPU + CPU |

**Device split.** The TTS backbone runs on the GPU through llama.cpp, because token-by-token
generation is the hot loop. NeuCodec runs on the CPU: its w2v-BERT semantic encoder alone is
about 2.3 GB in fp32 and doesn't fit next to the backbone in the 2050's ~3.7 GB of usable VRAM.

### How synthesis works
1. **Enroll once.** The reference clip (mono 16 kHz) is trimmed of leading and trailing
   silence (35 dB), capped at 12 s, and encoded to NeuCodec tokens. `VoiceProfile` stores
   those tokens, the reference transcript, and its language (`.pt` file). There is no
   per-call encoding.
2. **Phonemize.**
   - `en-us`: espeak-ng.
   - `hi-romanized` (typed Hinglish): `HinglishPhonemizer` routes each word to Hindi or
     English. A Hindi word is mapped back to Devanagari through three steps: a hand table of
     ambiguous function words and texting contractions, then a 7,148-entry lexicon built
     from the training corpus and keyed by consonant skeleton (`karna`/`krna` → करना), then
     transliteration rules. espeak `hi` then phonemizes the Devanagari. These are exactly the
     phonemes the model was trained on.
3. **Generate.** The prompt is `reference phonemes + target phonemes → reference codes`, and
   the backbone continues it with target speech tokens (`temperature=1.0`, `top_k=50`).
4. **Draw guard.** The expected length is predicted from the phoneme count at 10 phonemes/s.
   A draw is resampled (up to 3 attempts) if it is:
   - shorter than 0.7× expected (cut off),
   - longer than 1.8× expected (babble or repetition),
   - or near-silent (peak below 0.1).

   Generation is hard-capped at 2.5× expected. If no draw passes, the closest-to-expected
   draw is returned; `ValueError` is raised only when every draw is empty or silent.
5. **Decode.** NeuCodec turns the tokens into 24 kHz audio, and the Perth watermark is
   applied. `synthesize()` yields one array per sentence.

---

## Fine-tune (M6)

The stock NeuTTS Air is English-only. Typed Hinglish came out as unintelligible
English-phoneme guesses (code-mixed WER-style error 0.62; Whisper transcribed
*"Kal office mein meeting hai"* as *"Ophys, me, office, me"*).

### Data: `train_v3.parquet`
| source | pairs | content |
|---|---|---|
| OpenSLR 104 (MUCS 2021 Hindi–English) | 36,154 | code-switched speech |
| SPRINGLab/IndicTTS-Hindi | 2,303 | studio Hindi |
| SPRINGLab/IndicTTS-English | 3,000 | Indian-accented English |
| **total** | **41,457 pairs · 67.7 h · 524 speakers** | |

- **Pairing.** Each example is `(reference clip, target clip)` from the **same speaker,
  different utterance**, so the model learns to clone and not just to read. IndicTTS-English
  has no speaker labels and is self-paired. Mixing in multiple speakers keeps NeuTTS's
  zero-shot cloning intact.
- **Preprocessing.** Mono 16 kHz, NeuCodec-encoded. Hindi stays in **Devanagari** and goes
  through espeak `hi`; English words go through `en-us`, routed per word by script.
- **Held out.** `codemixed_eval_v3.parquet`: 3,959 SLR104 pairs (6.6 h), split by utterance.
- **What v3 fixed.** v1 and v2 phonemized Hindi through lossy romanization, so the model
  learned wrong phonemes (थोड़ा, में). That, not the training recipe, was the main cause of
  their poor Hinglish. v3 rebuilt the phonemes from the raw transcripts
  (`scripts/rebuild_corpus_v3.py`).

### Training: `train/finetune_lora.py` on Modal
| | |
|---|---|
| base | `neuphonic/neutts-air` (Qwen2.5-0.5B backbone, bf16 safetensors) |
| adapter | LoRA r=16, α=32, dropout 0.05 on `q,k,v,o,gate,up,down_proj` |
| optimizer | AdamW (fused), lr 1e-4, cosine, 3% warmup, 2 epochs |
| batch | 8 × 4 grad-accum = 32 sequences, max length 2,048 tokens |
| loss | next-token cross-entropy on **target speech codes only** (prompt and reference masked) |
| hardware | 1× NVIDIA A10G (24 GB), bf16 |

The vocabulary is 217k tokens (text plus 65k speech codes), so the stock forward pass would
build a `(B, T, 217652)` fp32 logits tensor: 26.6 GB at B=16. `_TargetOnlyLossTrainer`
projects only the target positions through `lm_head`, in gradient-checkpointed chunks.

### Export: `train/modal_export.py`
1. Merge LoRA into the base weights (an optional `--scale` multiplies the adapter strength).
2. Convert to GGUF with `convert_hf_to_gguf.py` (f16), then `llama-quantize` to **Q8_0**.
3. `fix_gguf_speech_tokens.py` re-tags the `<|speech_N|>` tokens as `USER_DEFINED`. The
   converter tags them `CONTROL`, which llama.cpp drops when detokenizing, so the backbone
   would generate speech codes and return empty text.

**Why Q8_0 instead of Q4_0.** The Q4 export of v1 left 11 of 12 eval clips silent, against
7 of 12 for its unquantized merge: the fine-tuned speech tokens don't survive 4-bit. Q8_0 is
595 MB and fits comfortably on the 2050. Quantization will be revisited for the Android
target, where size matters.

---

## Results

M5 harness (`eval/run_eval.py`), with one voice (`pritam`) and 12 sentences: 6 pure-English
and 6 code-mixed typed Hinglish.
- **SIM**: speaker similarity to the reference recordings (Resemblyzer, cosine).
- **err**: WER for English; loose romanized CER for code-mixed (Whisper transcript).
- **MOS**: predicted naturalness (UTMOS22-strong, 1–5).

| model | EN SIM | EN err ↓ | EN MOS ↑ | CM SIM | CM err ↓ | CM MOS ↑ |
|---|---|---|---|---|---|---|
| stock NeuTTS Air (Q4_0) | 0.721 | 0.129 | 2.80 | 0.740 | 0.620 | 2.84 |
| LoRA v1 (Q4_0) | 0.554 | 0.930 | 1.80 | 0.592 | 0.793 | 2.25 |
| LoRA v2 (Q8_0) + guard | 0.775 | 0.068 | 3.22 | 0.744 | 0.454 | 3.04 |
| **LoRA v3 (Q8_0) + guard — shipped** | **0.753** | **0.068** | **3.25** | **0.730** | **0.593** | **3.10** |
| *human recording, same sentences* | — | *0.472* | — | — | *0.628* | — |

Source: `eval/results/{stock_pritamT, lora_pritamT, lora2_guard, lora3_restored}.json`

**Shipped v3 against stock:**
- English WER is halved (0.129 → 0.068).
- Naturalness is up in both categories: +0.45 English, +0.26 code-mixed.
- Speaker similarity is held within noise.

**Reading the code-mixed error column.** Whisper cannot spell romanized Hindi: your own
recordings of the same sentences score 0.63, worse than every model. So CM err is not a
usable quality signal. v3 was selected over v2 by listening, because v2's
mis-phonemized Hindi is audible.

**Sample size.** Every row is one run of 6 clips per category, so treat differences under
about 0.05 as noise. Guard and sampling decisions used `scripts/bench_tts.py`, a multi-run
benchmark that flags `EMPTY`, `CUT`, `RUNAWAY`, `REPEAT`, `EN_MISS` and `HI_MISS` per clip.

### Latency
Measured on an RTX 2050 laptop, backbone on GPU, codec and ASR on CPU.

| stage | measured |
|---|---|
| TTS model load (once) | ~8 s |
| backbone generation | ~0.4 s per second of audio |
| codec decode (CPU) | ~0.2 s per second of audio |
| one sentence, end to end | ~1.2× real-time (5.5 s of audio in 6.4 s); a guard retry adds ~2 s for a 3 s sentence |
| ASR, faster-distil-whisper-large-v3 (CPU int8) | ~4 s per clip |

`synthesize()` streams per sentence, so time to first audio is the full synthesis time of
the first sentence. Sub-sentence streaming and an end-to-end latency budget are the next
milestone (v1.1).

---

## Setup

```bash
uv sync                 # Python 3.11 (pinned for llama-cpp-python CUDA wheels)
```

Weights are kept in `models/` (gitignored). The TTS backbone defaults to
`models/neutts-hinglish-v3-Q8_0.gguf`. NeuCodec, Smart Turn and Silero download on first use.

| env var | default | purpose |
|---|---|---|
| `RESONA_BACKBONE_PATH` | `models/neutts-hinglish-v3-Q8_0.gguf` | TTS backbone (`models/neutts-air-Q4_0.gguf` = stock) |
| `RESONA_ASR_PATH` | `small` | faster-whisper model name or local directory |
| `RESONA_ASR_LANGUAGE` | `en` | `auto` for detection, or a language code |
| `RESONA_ASR_INITIAL_PROMPT` | empty | vocabulary hint for names and terms |
| `RESONA_LLM_PATH` | Llama-3.2-3B-Instruct Q4_K_M (Hugging Face) | local GGUF for `generate()` |
| `RESONA_SMART_TURN_REPO` | `pipecat-ai/smart-turn-v3` | turn-detection model |
| `RESONA_TEMPERATURE` | `1.0` | backbone sampling temperature |
| `RESONA_TTS_VERIFY` | `0` | `1` = check each draw with Whisper tiny. It catches some dropped words, but Hinglish synthesis went from ~4 s to ~17 s per sentence, so it's off for live use |

## Usage

```python
import soundfile as sf
from resona_base import VoiceProfile, enroll, synthesize, transcribe, generate

profile = enroll(ref_audio_16k, "Exact transcript of the reference clip.")   # once per voice
profile.save("profiles/me.pt")

profile = VoiceProfile.load("profiles/me.pt")
for i, chunk in enumerate(synthesize("Kal office mein meeting hai.", profile, language="hi-romanized")):
    sf.write(f"out_{i}.wav", chunk, 24_000)          # float32, 24 kHz, one array per sentence

text = transcribe(mic_audio, 16_000)
for sentence in generate([{"role": "user", "content": text}]):
    ...                                             # sentences stream as the LLM produces them
```

**Reference clips.** 6–12 s of natural speech, and `ref_text` must match it word for word.
A clip that ends in silence primes the backbone to generate silence: `enroll()` trims it,
but profiles made before 2026-11-11 should be re-enrolled.

### Scripts
| script | purpose |
|---|---|
| `scripts/enroll_mic.py <name>` | record a reference from the mic and save `profiles/<name>.pt` |
| `scripts/say.py --voice <name> --text ... [--language hi-romanized] [--save]` | speak text, with per-sentence timing |
| `scripts/run_harness.py --voice <name>` | full sequential loop: mic → turn → ASR → LLM → TTS |
| `scripts/trim_profile.py <name>` | trim silence from an existing profile (backs it up) |
| `scripts/show_phonemes.py` | print the Hinglish word routing and phonemes for the eval sentences |
| `eval/run_eval.py --tag <t> --voices <name> [--save-audio]` | SIM / err / MOS table |
| `scripts/bench_tts.py --tag <t> --runs 3` | multi-run TTS failure benchmark |

Corpus and training pipeline: `scripts/fetch_corpus.py` → `scripts/prepare_corpus.py` →
`scripts/rebuild_corpus_v3.py` → `train/modal_train.py` → `train/modal_export.py`.

---

## Known limitations
- **Digits.** Phrases like "6 bje" are often dropped or garbled. Write numbers as words.
- **Sampling errors.** A draw occasionally drops or slurs a word while still having the
  right length and volume, so the length guard can't see it.
- **Prosody** leans read-aloud, inherited from read and lecture-style training speech.
- **No pure-Hindi evaluation.** Only English and code-mixed are measured.
- **Single-voice evaluation.** The results table uses one speaker.
- **Latency.** First audio waits for the whole first sentence (see Latency).

## Layout
```
src/resona_base/   the API: tts, asr, turn, llm, voice_profile, phonemize_hi, util
                   (+ hinglish_lexicon.json)
eval/              M5 harness: run_eval, sim, mos, synth_wer, sentences; results/*.json
train/             LoRA training, merge and GGUF export (Modal)
scripts/           runners, corpus pipeline, benchmarks
models/ profiles/ data/   gitignored: weights, voice profiles, corpus
```
