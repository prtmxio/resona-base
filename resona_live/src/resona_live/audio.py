import os

from resona_live.frames import MIC_SR, TTS_SR

_CANDIDATES = (None, "pulse", "pipewire", "default")


def _probe(device, kind: str, rate: int) -> bool:
    import sounddevice as sd

    check = sd.check_input_settings if kind == "input" else sd.check_output_settings
    try:
        check(device=device, channels=1, samplerate=rate)
    except (sd.PortAudioError, ValueError):
        return False
    return True


def select_audio_device(probe=_probe):
    forced = os.environ.get("RESONA_AUDIO_DEVICE")
    if forced:
        return int(forced) if forced.isdigit() else forced
    for device in _CANDIDATES:
        if probe(device, "input", MIC_SR) and probe(device, "output", TTS_SR):
            return device
    raise RuntimeError(
        "no audio device accepted 16 kHz input and 24 kHz output; "
        "set RESONA_AUDIO_DEVICE to a name or index from sd.query_devices()"
    )
