import subprocess

MODULE = "module-echo-cancel"
SINK_NAME = "resona_aec_sink"
SOURCE_NAME = "resona_aec_src"
TIMEOUT_S = 5


class AecError(RuntimeError):
    pass


def pactl(args: list[str]) -> str:
    try:
        done = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=TIMEOUT_S)
    except FileNotFoundError:
        raise AecError("pactl not found; echo cancellation needs PipeWire or PulseAudio with pactl") from None
    except subprocess.TimeoutExpired:
        raise AecError(f"pactl {' '.join(args)} timed out after {TIMEOUT_S} s") from None
    if done.returncode != 0:
        raise AecError(f"pactl {' '.join(args)} failed: {done.stderr.strip() or done.returncode}")
    return done.stdout


class AecSession:
    def __init__(self, run=pactl):
        self.run = run
        self.module_id: str | None = None
        self.prev: dict[str, str] = {}
        self.set_default = False

    def _names(self, kind: str) -> set[str]:
        return {line.split("\t")[1] for line in self.run(["list", "short", kind]).splitlines() if "\t" in line}

    def _unload_stale(self) -> None:
        for line in self.run(["list", "modules", "short"]).splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[1] == MODULE and (SINK_NAME in parts[2] or SOURCE_NAME in parts[2]):
                self.run(["unload-module", parts[0]])

    def start(self) -> str:
        try:
            self._unload_stale()
            for kind in ("sink", "source"):
                name = self.run([f"get-default-{kind}"]).strip()
                # still pointing at our own stale device means there is no real default to cancel against
                self.prev[kind] = "" if name in (SINK_NAME, SOURCE_NAME) else name
                if not self.prev[kind]:
                    raise AecError(f"no usable default {kind} to cancel echo against")
            args = ["load-module", MODULE, "aec_method=webrtc", f"source_name={SOURCE_NAME}", f"sink_name={SINK_NAME}",
                    f"source_master={self.prev['source']}", f"sink_master={self.prev['sink']}", "aec_args=webrtc.gain_control=false"]
            try:
                self.module_id = self.run(args).strip()
            except AecError as e:
                raise AecError(f"{MODULE} unavailable: {e}") from None
            if SINK_NAME not in self._names("sinks") or SOURCE_NAME not in self._names("sources"):
                raise AecError(f"{MODULE} loaded but {SINK_NAME}/{SOURCE_NAME} did not appear")
            self.set_default = True
            self.run(["set-default-sink", SINK_NAME])
            self.run(["set-default-source", SOURCE_NAME])
        except BaseException:
            self.stop()
            raise
        return f"webrtc, source={SOURCE_NAME}, sink={SINK_NAME}"

    def _try(self, args: list[str]) -> str:
        try:
            return self.run(args).strip()
        except Exception:
            return ""

    def stop(self) -> None:
        if self.set_default:
            for kind, ours in (("sink", SINK_NAME), ("source", SOURCE_NAME)):
                if self.prev.get(kind) and self._try([f"get-default-{kind}"]) == ours:
                    self._try([f"set-default-{kind}", self.prev[kind]])
        if self.module_id is not None:
            self._try(["unload-module", self.module_id])
        self.module_id, self.set_default = None, False

    def __enter__(self) -> "AecSession":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
