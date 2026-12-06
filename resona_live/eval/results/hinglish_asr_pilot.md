# Hinglish ASR pilot

One speaker reading 20 written Hinglish sentences (`data/hinglish_eval/sentences.txt`, 111 reference words) into a headset
mic, 16 kHz. Word error is a word-level edit distance against the written text, lower-cased letters only, so romanized
spelling variants of the same Hindi word count as errors. CPU int8, beam 1, VAD filter on, median and max per clip.

| Setup | Word error | Median / max per clip |
|---|---|---|
| Whisper base, language forced to English (previous default) | 1.36 | 0.91 s / 1.41 s |
| Whisper small, forced to Hindi, Hinglish example prompt, temperature 0 | 0.68 | 0.96 s / 2.52 s |
| Oriserve Whisper-Hindi2Hinglish-Swift (base size), English token, loop guards | 0.48 | 0.37 s / 0.47 s |
| same through the app's code path (`hinglish_call`, with fallbacks) | 0.50 | 0.39 s / 0.45 s |
| Oriserve Whisper-Hindi2Hinglish-Apex (turbo size), English token | 0.40 | 3.99 s / 8.04 s |

- Swift with the Hindi token and no guards looped on one quiet clip (repeating "haan"); `no_repeat_ngram_size=3` and
  `max_new_tokens=60` removed that.
- Swift with the Hindi token and guards: 0.51. Apex with the Hindi token emitted Devanagari loops on two clips; with the
  English token it emitted a literal `nan` on several clips, probably an int8 conversion problem.
- Clip 04 is a poor take (Silero scores it as non-speech, every model failed on it) and is included in these numbers.
- Small sample, one speaker, one session; the models' own reported word errors are on other data and are not comparable.
