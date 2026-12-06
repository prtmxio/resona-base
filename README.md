# Resona

This repo holds two parts: `resona_base/` (the speech engine, v1.1, described below) and `resona_live/` (the real-time runtime: L0 to L3 done with open items; see below).

## resona_base

Offline speech engine for Resona: turn detection, speech recognition, a streaming LLM, and
voice-cloned TTS with a NeuTTS Air backbone fine-tuned for Hinglish (code-mixed Hindi–English).
Built to run on a 4 GB consumer GPU (RTX 2050).

`resona_base` is the model layer. It exposes five functions and a `VoiceProfile` type.
`resona_live` (the next folder in this repo) builds the real-time, interruptible runtime on top of them.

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
| `transcribe(audio, sr, language=None)` | faster-whisper (`base` by default) | CTranslate2, int8 | CPU |
| `generate(messages)` | Llama-3.2-3B-Instruct Q4_K_M by default | llama-cpp-python | GPU |
| `enroll(ref_audio, ref_text, ref_language)` | NeuCodec encoder | PyTorch | CPU |
| `synthesize(text, profile, language)` | NeuTTS Air backbone + NeuCodec decoder | llama.cpp + PyTorch | GPU + CPU |

**Device split.** The TTS backbone runs on the GPU through llama.cpp, because token-by-token
generation is the hot loop. NeuCodec runs on the CPU: its w2v-BERT semantic encoder alone is
about 2.3 GB in fp32 and doesn't fit next to the backbone in the 2050's ~3.7 GB of usable VRAM.

### How synthesis works
1. **Enroll once.** The reference clip (mono 16 kHz) is trimmed to the speech using that
   recording's own noise floor (frames well above the 10th-percentile level are speech, so
   it adapts to each mic and room), capped at 12 s, peak-normalized to 0.9, and encoded to
   NeuCodec tokens. Normalizing matters because the model copies the reference's loudness.
   `VoiceProfile` stores those tokens, the reference transcript, and its language (`.pt`
   file). There is no per-call encoding.
2. **Phonemize.**
   - `en-us`: espeak-ng.
   - `hi-romanized` (typed Hinglish): `HinglishPhonemizer` routes each word to Hindi or
     English. A Hindi word is mapped back to Devanagari through three steps: a hand table of
     ambiguous function words and texting contractions, then a 7,148-entry lexicon built
     from the training corpus and keyed by consonant skeleton (`karna`/`krna` → करना), then
     transliteration rules. Digits become Hindi number words (6 → छह, 500 → पाँच सौ, up to
     99,999). `scripts/audit_lexicon.py` lists which words in a text reach the weakest stages. espeak `hi` then phonemizes the Devanagari. These are exactly the
     phonemes the model was trained on.
3. **Generate.** The prompt is `reference phonemes + target phonemes → reference codes`, and
   the backbone continues it with target speech tokens (`temperature=1.0`, `top_k=50`).
4. **Draw guard.** The expected length is predicted from the phoneme count at the speaker's
   own rate: reference phonemes per second of reference audio, clamped to 7-13 phonemes/s
   (10 if there is no transcript).
   A draw is resampled (up to 3 attempts) if it is:
   - shorter than 0.7× expected (cut off),
   - longer than 1.8× expected (babble or repetition),
   - or near-silent (peak below 0.1).

   Generation is hard-capped at 2.5× expected. If no draw passes, the closest-to-expected
   draw is returned; `ValueError` is raised only when every draw is empty or silent.
5. **Decode.** NeuCodec turns the tokens into 24 kHz audio, and the Perth watermark is
   applied. Each sentence is scaled down if its peak exceeds 0.95, so loud draws don't clip.
   `synthesize()` yields one array per sentence.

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
Measured on an RTX 2050 laptop (4 GB): TTS backbone (Q8, 0.6 GB) and the LLM
(Gemma-e2b Q4_K_M, 3.2 GB) on GPU, codec and ASR on CPU. `scripts/measure_latency.py` feeds
recorded speech through the whole loop and reports the median time from end of speech to
first audio (10 turns, models warm).

| stage | v1 (distil-large-v3 ASR) | v1.1 (`base` ASR) |
|---|---|---|
| end-of-turn wait (0.8 s trailing silence + polling) | 1.05 s | 1.05 s |
| turn check (Silero + Smart Turn) | 0.04 s | 0.05 s |
| ASR (CPU int8) | 5.1 s | 0.58 s |
| LLM, first sentence | 0.56 s | 0.18 s |
| TTS, first sentence | 3.2 s | 2.8 s |
| **end of speech to first audio (median)** | **10.3 s** | **4.6 s** |

- **ASR was half the delay.** Whisper pads every clip to a 30 s window, so the large
  encoder's cost is fixed per call: distil-large-v3 took ~5 s for a 2.5 s clip and for a
  10 s clip alike, regardless of beam size. `base` takes ~0.5 s, and on the code-mixed test
  clips it was not worse (6 clips, so indicative only). Whisper's Hinglish transcripts are
  poor with every model tried, so little accuracy is lost. Override with `RESONA_ASR_PATH`.
- **TTS is now 60% of the wait.** One sentence synthesizes at ~1.0x real-time (2.6 s of
  audio in 2.8 s) with the backbone ~0.4 s and codec ~0.2 s per second of audio, and a guard
  retry adds ~2 s (the 9.7 s worst case was a retry). `synthesize()` yields whole
  sentences, so first audio waits for the first sentence. Chunk-level streaming belongs in
  `resona_live`, whose frame pipeline streams naturally.
- `scripts/run_harness.py` polls the mic every 0.2 s and plays sentence N while sentence
  N+1 is generated, so replies have no synthesis gaps.
- One-time loads: TTS ~5-25 s depending on disk cache, LLM ~2-9 s, ASR 0.3 s.

---|---|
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
cd resona_base          # all commands below run from this folder
uv sync                 # Python 3.11 (pinned for llama-cpp-python CUDA wheels)
```

Weights are kept in `models/` (gitignored). The TTS backbone defaults to
`models/neutts-hinglish-v3-Q8_0.gguf`. NeuCodec, Smart Turn and Silero download on first use. Once everything is cached, set
`HF_HUB_OFFLINE=1` so loads never wait on the network.

| env var | default | purpose |
|---|---|---|
| `RESONA_BACKBONE_PATH` | `models/neutts-hinglish-v3-Q8_0.gguf` | TTS backbone (`models/neutts-air-Q4_0.gguf` = stock) |
| `RESONA_ASR_PATH` | `base` | faster-whisper model name or local directory (`transcribe()` also takes `model`, `initial_prompt` and `decode` per call) |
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
| `scripts/measure_latency.py` | per-stage latency of the full loop on recorded speech |
| `scripts/audit_lexicon.py [file]` | list words that reach the weakest Hinglish phonemizer stages |
| `scripts/audio_device.py` | picks a working PortAudio device (falls back to `pulse`); override with `RESONA_AUDIO_DEVICE` |
| `scripts/trim_profile.py <name>` | trim silence from an existing profile (backs it up) |
| `scripts/show_phonemes.py` | print the Hinglish word routing and phonemes for the eval sentences |
| `eval/run_eval.py --tag <t> --voices <name> [--save-audio]` | SIM / err / MOS table |
| `scripts/bench_tts.py --tag <t> --runs 3` | multi-run TTS failure benchmark |

Corpus and training pipeline: `scripts/fetch_corpus.py` → `scripts/prepare_corpus.py` →
`scripts/rebuild_corpus_v3.py` → `train/modal_train.py` → `train/modal_export.py`.

---

## Known limitations
- **Numbers.** Digits are read as Hindi number words in Hinglish mode (checked by ear on
  one sentence). Times like `6:30`, decimals and numbers above 99,999 are not converted.
- **Sampling errors.** A draw occasionally drops or slurs a word while still having the
  right length and volume, so the length guard can't see it.
- **Prosody** leans read-aloud, inherited from read and lecture-style training speech.
- **No pure-Hindi evaluation.** Only English and code-mixed are measured.
- **Narrow evaluation.** The results table uses one speaker, 6 sentences per category. The
  3-run bench covers more draws but one voice; differences under ~0.05 are noise.
- **Latency.** ~4.6 s from end of speech to first audio. First audio waits for the whole
  first sentence; chunk-level streaming is planned in `resona_live` (see Latency).

## Layout
```
src/resona_base/   the API: tts, asr, turn, llm, voice_profile, phonemize_hi, util
                   (+ hinglish_lexicon.json)
eval/              M5 harness: run_eval, sim, mos, synth_wer, sentences; results/*.json
train/             LoRA training, merge and GGUF export (Modal)
scripts/           runners, corpus pipeline, benchmarks
models/ profiles/ data/   gitignored: weights, voice profiles, corpus
```

---

## resona_live

The real-time runtime. It uses `resona_base` only through its five functions and `VoiceProfile`.
Each model is one processor with its own single-worker pool, connected by bounded queues of
frozen frames (`AudioIn`, `TurnEnd`, `Transcript`, `LLMText`, `TTSAudio`, `Interrupt`, `Control`),
and every frame carries a turn number so stale work is dropped. Status: L0 (runtime core),
L1 (overlap), L2 (barge-in) and L3 (switchable companions) are done, with the open items listed under Barge-in and Companions. After L3 the work went into live-use quality: the pieces below (conversation behaviour, a Hinglish companion, Silero VAD, an optional voice check). The TUI is not built yet.

**Latency (L1).** About 3.2 to 4.3 s from the turn-end decision to first audio (medians across
L1 runs on recorded clips; individual turns range from about 1.6 s to 20 s). Chunked TTS was not
clearly better than sentence mode (within noise). Starting ASR on a speech pause cut the ASR
stage by about 0.46 s (paired median), but the net end-to-end change was within noise
(`resona_live/eval/results/run_l1_*.json`).

### Barge-in (L2)
`MicSource` watches the live mic in 25 ms frames. Speech (rms of at least 0.01) lasting 250 ms,
with dips of up to two frames tolerated, fires an `Interrupt`: the turn number is bumped, every
queue is flushed, the Speaker fades out over 10 ms, and the LLM closes its generator. History
keeps only the sentences that were fully heard, and the interrupting speech, including a
500 ms pre-roll, becomes the start of the next turn. The detector is plain loudness, so it
cannot tell a cough from speech. It is built for headphones, with no echo cancellation. (This section
describes the loudness-only detector the numbers below were measured with; the default detector is
now Silero VAD plus the loudness floor, see Speech detection and the voice check.)

Measured with `scripts/run_l2.py --auto-trials 30` (real models and Speaker on the 4 GB GPU, a
recorded clip fed in place of the mic, cuts at think time, early, mid, sentence boundary, last
sentence and drain; results in `resona_live/eval/results/l2_auto_30.json`):

| measure | result |
|---|---|
| clean yields (cut, no stale audio, correct history) | 30 of 30, no "late" trials |
| fade ends near silence (last 1 ms of the cut block below 0.01; not an audibility test) | 25 of 25 (the 5 think trials had no audio to cut) |
| stop time, speech start to silence | median 425 ms, p95 448 ms (n=25) |
| of which detection / output | 256 ms / 169 ms |
| live-mic estimate (+25 ms block, +25 ms input latency, not measured) | median 475 ms, p95 498 ms |

- With a 250 ms minimum speech the stop time cannot reach 200 to 300 ms. The live-mic estimate
  misses the 450 ms median target the milestone was planned with by about 25 ms; p95 is within
  the 600 ms target.
- **False triggers** (assistant speaking, user silent, wired earphone mic, quiet room): 0 in 10
  replies (about 540 s of floor time; `l2_false_trigger_10.json`), then 1 in 5 in an earlier run
  that used a prompt making replies longer than its timeout (`l2_false_trigger_smoke.json`). That
  fire looked like a short sound, not leakage. This is too small a sample to bound the per-reply
  rate below about 25%. Single frames reached rms 0.04, about four times the threshold, so only
  the 250 ms rule keeps the detector quiet.
- **Re-listen** (a TurnEnd, a transcript and a new LLM call for the interrupting speech) worked
  in 14 of the 30 trials: all of those using pure-EN_3 and pure-EN_4, none of those using
  pure-EN_1 and pure-EN_2. The cause is not diagnosed. It may be how those clips were cut, not
  the pipeline, but that is untested.
- Not covered: the live mic hardware path (only 2 human-spoken cuts were measured, at 444 and
  449 ms), echo from speakers, other voices, other rooms. A running TTS draw cannot be stopped,
  so the next reply can wait for the current draw to finish.

### Companions (L3)
`python -m resona_live.app` runs a conversation with any of several voices, fully offline
(it forces the Hugging Face offline mode and refuses to start if another GPU job is running).
Companions are listed in a TOML file (`companions.example.toml`; a local `companions.toml` is
gitignored): a name, a `VoiceProfile`, a language and a short personality. The personality is sent
as a first message in that companion's own history, so `resona_base.generate` is unchanged. Each
companion keeps a separate in-memory history (oldest turns are dropped past 6000 characters).
Type a number or a name to switch; the switch is applied only once the current reply has ended
and the mic is idle, never in the middle of a reply. Quit with `quit`.

Checked with `scripts/run_l3.py --auto --sink device --repeats 3` (real models, recorded clips as
the mic, a scripted conversation: reply, switch typed mid-reply, reply, barge-in, switch at idle,
reply, quit; `eval/results/l3_real_device.json`) and once more with no network interface at all
(`l3_offline.json`, one repeat):

- All checks passed in both runs: each reply used the active companion's voice and an exact
  per-companion message list, switches applied only at idle, the barge-in cut a reply, quit took
  0.03 s. Zero INET connect attempts were seen at the Python level (C libraries are not covered).
- **Latency, and a bug found and fixed.** The first run had 10 of 18 turns end only at the 20 s
  cap (20 to 28 s). Cause: Smart Turn scores two of the four test clips (pure-EN_1, pure-EN_2,
  about 1.3 to 1.8 s of speech) as unfinished, and its decision cannot change once trailing
  silence passes 0.8 s, so more silence never helped; the turn had no fallback before the cap.
  Fix: `Turn` now also ends a turn after 2 s of quiet. Re-run on the silent sink (3 repeats,
  `l3_sim_fallback.json`): no turn reached the cap, and the first audio came 3.4 to 9.4 s after
  the last speech frame (median 5.0 s, n=9, one 0.3 s barge-in outlier). That includes the 2 s
  fallback wait, so replies Smart Turn ends itself are faster (1.6 to 4.7 s in the first run).
  The fallback assumes the noise floor stays below 10% of the speech peak. Not re-run on the
  speakers.
- Not covered: a real human conversation (tested only with recorded clips), spoken confirmation
  of a switch, and personalities were not judged by listening.

### Running it live
```bash
cd resona_live
UV_PROJECT_ENVIRONMENT=$PWD/../resona_base/.venv uv run --no-sync python -m resona_live.app [--aec] [--half-duplex] [--debug]
```

| flag | effect |
|---|---|
| `--half-duplex` | ignore the mic while a reply plays (no barge-in); the safe choice in a noisy room |
| `--aec` | load PipeWire/Pulse `module-echo-cancel` (webrtc) for the session so the reply does not leak into the mic; `--aec-warmup S` adapts it first |
| `--echo-k X` | echo threshold multiplier from calibration (`[audio] echo_k`) |
| `--no-vad` | detect speech by loudness only |
| `--speech-rms X` | loudness floor for speech (default 0.01; `[audio] speech_rms`) |
| `--no-verify` | ignore an enrolled voice print |
| `--debug` | print interrupts, heard-sentence counts and TTS drops; save each turn's audio to `$TMPDIR/resona_debug_clips/turnNNN.wav` with its length and level |

`[audio]` keys in the companions TOML mirror these (`vad`, `vad_idle`, `vad_speaking`, `verify`, `verify_idle`,
`verify_speaking`, and the echo keys); see `companions.example.toml`.

**Pick the right microphone first.** The app records from the system default input. On the test laptop that was
the built-in digital mic (rms 0.2 in a reading hall, so it never went quiet) while the headset mic sat idle at
rms 0.005. Check with `pactl get-default-source` and set it with `pactl set-default-source <name>`.

### Conversation behaviour
Found and fixed while using it live. The figures in this section and the next two are small ad hoc checks on one
speaker's session (real LLM or saved clips); only the two `eval/results/*_pilot.md` files back numbers with a saved table.
- **Free-form instructions, no hardcoded commands.** The persona carries a short rule block (`RULES` in
  `companions.py`): long requests (a recipe, a story, counting) are answered in full, a changed request replaces
  the old one, "stop" or "forget it" gets a few words.
- **Interrupted replies.** A reply the user did not hear is stored as a bare `(cut off)` turn instead of merging the
  next user message into the previous one. Merged fragments made the model answer the oldest topic; in a
  four-scenario check on the real LLM, the "pause" and "count-loop" scenarios went from 0 of 3 to 3 of 3 correct
  answers with separate turns (`LLM` heard handler).
- **TTS.** Sentences longer than 240 characters are cut on words so the backbone can speak them, and leading and
  trailing silence is trimmed. About 6 to 9% of draws are still bad (it varies by voice); `--debug` logs dropped ones.
- **ASR.** Short clips under 2 s that already contain speech are re-run once with a command-word prompt
  ("Stop. Wait. Hold on. No."), because a lone "stop" was misheard about half the time.

### Hinglish companion (beta)
A companion with `language = "hi-romanized"` speaks and listens in code-mixed Hinglish; English companions are unchanged.
- **LLM.** `resona_base.generate` stays English-only; the persona tells the model to answer in romanized
  Hinglish whatever the user speaks (see `companions.example.toml`). On six English prompts, 5 of 6 replies were
  Hinglish and none used Devanagari. Hinglish companions also get a built-in rule to write numbers as digits, because
  the model garbles Hindi number words past ten and the Hinglish TTS reads digits as Hindi (counting prompts 0 of 8 to
  9 of 10).
- **ASR.** When the active companion is Hinglish, the app uses a Hindi-to-romanized Whisper checkpoint
  (`Oriserve/Whisper-Hindi2Hinglish-Swift`, converted to CTranslate2 int8) with loop guards. Convert it once, with
  network access, from `resona_base`:
  ```bash
  .venv/bin/ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Swift \
      --output_dir models/asr_ct2/hinglish-Swift --quantization int8 --copy_files tokenizer.json preprocessor_config.json
  ```
  `RESONA_HINGLISH_ASR_PATH` overrides the location. If it is missing the app falls back to Whisper `small` forced to
  Hindi with a Hinglish prompt (needs the `small` weights). Output in another script, or only punctuation, falls back to
  the English pass.
- **Measured** on 20 read sentences of one speaker (111 words; word error against the written text,
  headset mic): base forced to English 1.36, small + Hindi 0.68, Swift 0.50 (median 0.39 s per clip on CPU). A larger
  Oriserve checkpoint (Apex, turbo-sized) reached 0.40 but produced `nan` tokens on several clips and took about 4 s.
  Word error of 0.5 means about half the words are still wrong. The LLM often copes, but answers to half-heard
  questions can be off.
- **Voice.** Use a voice profile that works in `hi-romanized`: one Hindi-reference enrollment produced audio for only 1
  of 6 test sentences, while three English-reference profiles produced 6 of 6 in `hi-romanized`.

### Speech detection and the voice check
- **Silero VAD (default).** `MicSource` counts a frame as speech when Silero's probability is at least 0.5 (0.8 while the
  assistant is speaking) and the loudness is above the floor. The floor stays because Silero ignores level, so a quiet talker
  across the room would otherwise count. In a local, unsaved check, a 7.5-minute recording of a room with a median rms of 0.018 (above the old
  0.01 threshold), the old detector treated 97% of frames as speech and never released; the VAD fired on 0 frames.
  On 20 clips of one speaker, loudness-only fired on 20 of 20 and VAD plus loudness on 19 of 20 (the miss is a take Silero
  scores as non-speech). The `run_l2` barge-in trials were **not** re-run with the VAD, and the VAD cannot reject other people's
  speech.
- **Voice check (optional, off until you enroll).** `python scripts/enroll_voice.py --record 12` (or `--wav`) stores a voice
  print under `resona_live/data/private/` (gitignored). While it exists, a burst of speech is held until up to 1 s of voiced audio
  matches that print, scored at 0.5, 0.75 and 1.0 s (Resemblyzer on CPU, 12 ms per score); it then starts the turn, or the barge-in, with the held audio
  included. Cosine thresholds are 0.57 idle and 0.60 while the assistant speaks. One-speaker pilot
  (`eval/results/voice_check_pilot.md`): the enrolled speaker's held-out clips 15 of 15 accepted, 80 clips of four
  synthetic other voices 0 of 80, a clone of the speaker's own voice 2 of 28. Trade-off: acceptance came a median 1.4 s after the clip started, so barge-in is much slower than the 425 ms
  median measured above without the check. Not measured: real strangers, other days or
  microphones, whispered speech, continuous speech from someone else, and very short words, which will likely be rejected.
- Tools: `scripts/replay_detector.py` replays recordings through the detector (energy vs VAD, or `--voice` with `--clips` and
  `--others`); `scripts/enroll_voice.py` enrolls.

### Known limits (live use)
- Recognition of spoken Hinglish is the weak link (above); a larger model or fine-tuning on labelled Hinglish speech is untried.
- The small LLM (Gemma e2b) gives uneven answers and odd Hindi grammar.
- With a 4 GB GPU shared by the LLM and TTS, ASR runs on the CPU; a bigger LLM does not fit.
- Barge-in in noisy rooms: the VAD stops noise from triggering, the voice check handles other voices at the cost of latency;
  `--half-duplex` avoids the problem entirely.
- Live double-talk quality with `--aec` and the voice check has not been judged by ear.
