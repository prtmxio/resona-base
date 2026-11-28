import os

import sounddevice as sd

_FALLBACKS = ("pulse", "pipewire", "default")


def _opens(device, rate: int) -> bool:
    try:
        with sd.InputStream(device=device, samplerate=rate, channels=1), sd.OutputStream(
            device=device, samplerate=rate, channels=1
        ):
            return True
    except sd.PortAudioError:
        return False


def select_audio_device(rate: int = 16000) -> None:
    # PortAudio's ALSA "default" can be routed to a sound server that isn't
    # running, which makes every open fail even though the hardware is fine.
    # RESONA_AUDIO_DEVICE (name or index) forces a device; otherwise try the
    # default and fall back to the first named device that opens.
    forced = os.environ.get("RESONA_AUDIO_DEVICE")
    if forced:
        sd.default.device = int(forced) if forced.isdigit() else forced
        return
    if _opens(None, rate):
        return
    for name in _FALLBACKS:
        if _opens(name, rate):
            sd.default.device = name
            print(f"audio: default device failed to open, using '{name}'")
            return
    raise RuntimeError("no audio device opened; set RESONA_AUDIO_DEVICE to a name or index from sd.query_devices()")
