import jiwer

# Normalize both sides before diffing — otherwise casing/punctuation
# differences between ASR output and the original input text inflate WER
# without reflecting any real intelligibility problem.
_NORMALIZE = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


def synth_wer(reference_text: str, hypothesis_text: str) -> float:
    return jiwer.wer(
        reference_text,
        hypothesis_text,
        reference_transform=_NORMALIZE,
        hypothesis_transform=_NORMALIZE,
    )
