# Voice check pilot

Optional speaker check on top of the Silero VAD trigger. One speaker, 20 read sentences, so indicative only.

Setup: enrolled from clips 01, 02, 03, 05 (7.9 s of voiced speech, mean of 1.5 s windows, hop 0.75 s). Clip 04 was excluded
(Silero scores it as non-speech). Held-out test clips 06-20. "Other voices" are 80 clips of four cloned voices
saying the same sentences, a stand-in for strangers, not real people. Thresholds 0.57 idle / 0.60 while the assistant speaks.
Replayed through `MicSource.listen` with `scripts/replay_detector.py --voice`.

| Audio | Accepted | Median accept after clip start |
|---|---|---|
| Held-out clips of the enrolled speaker | 15/15 | 1.40 s |
| 80 clips, four cloned other voices | 0/80 | - |
| 28 clips, clone of the enrolled speaker's own voice | 2/28 | 1.31 s |

Enrollment window length mattered (user's lowest 1.0 s score minus the other voices' highest):

| Enrollment segment | Margin |
|---|---|
| 1.5 s, hop 0.75 s (used) | +0.10 |
| 2.0 s, hop 1.0 s | +0.01 |
| 3.0 s, hop 1.5 s | +0.02 |

Not measured: real strangers, a different day or microphone, whispered or ill speech, utterances shorter than about 0.5 s
(scored on little audio, likely rejected), continuous speech from another person, barge-in latency end to end,
CPU contention. Embedding cost 12 ms per score on an idle CPU.
