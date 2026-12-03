import subprocess

import pytest

import resona_live.aec as aec
from resona_live.aec import SINK_NAME, SOURCE_NAME, AecError, AecSession


class FakePactl:
    def __init__(self, sink="real_sink", source="real_source", modules=(), fail=None):
        self.calls, self.sink, self.source, self.fail = [], sink, source, fail
        self.modules = list(modules)
        self.sinks, self.sources = [sink], [source]
        self.next_id = 42
        self.hide_names = False

    def __call__(self, args):
        self.calls.append(list(args))
        if self.fail and args[0] == self.fail:
            raise AecError(f"{args[0]} refused")
        if args == ["list", "modules", "short"]:
            return "\n".join(f"{i}\t{name}\t{arg}" for i, name, arg in self.modules)
        if args[0] == "unload-module":
            gone = [m for m in self.modules if m[0] == args[1]]
            self.modules = [m for m in self.modules if m[0] != args[1]]
            if any(m[1] == "module-echo-cancel" and SINK_NAME in m[2] for m in gone):
                self.sinks = [s for s in self.sinks if s != SINK_NAME]
                self.sources = [s for s in self.sources if s != SOURCE_NAME]
                if self.sink == SINK_NAME:
                    self.sink = "real_sink"
                if self.source == SOURCE_NAME:
                    self.source = "real_source"
            return ""
        if args[0] == "get-default-sink":
            return self.sink + "\n"
        if args[0] == "get-default-source":
            return self.source + "\n"
        if args[0] == "load-module":
            module_id = str(self.next_id)
            self.modules.append((module_id, args[1], " ".join(args[2:])))
            if not self.hide_names:
                self.sinks.append(SINK_NAME)
                self.sources.append(SOURCE_NAME)
            return module_id + "\n"
        if args[:2] == ["list", "short"]:
            return "\n".join(f"1\t{n}\tPipeWire\ts32le 2ch\tRUNNING" for n in (self.sinks if args[2] == "sinks" else self.sources))
        if args[0] == "set-default-sink":
            self.sink = args[1]
        if args[0] == "set-default-source":
            self.source = args[1]
        return ""

    def verbs(self):
        return [c[0] if c[0] != "list" else " ".join(c[:3]) for c in self.calls]


def test_start_and_stop_order_and_arguments():
    pactl = FakePactl()
    session = AecSession(pactl)
    status = session.start()
    assert status == f"webrtc, source={SOURCE_NAME}, sink={SINK_NAME}"
    assert pactl.verbs() == ["list modules short", "get-default-sink", "get-default-source", "load-module",
                             "list short sinks", "list short sources", "set-default-sink", "set-default-source"]
    load = next(c for c in pactl.calls if c[0] == "load-module")
    assert load[1:] == ["module-echo-cancel", "aec_method=webrtc", f"source_name={SOURCE_NAME}", f"sink_name={SINK_NAME}",
                        "source_master=real_source", "sink_master=real_sink", "aec_args=webrtc.gain_control=false"]
    assert (pactl.sink, pactl.source) == (SINK_NAME, SOURCE_NAME)
    pactl.calls.clear()
    session.stop()
    assert pactl.verbs() == ["get-default-sink", "set-default-sink", "get-default-source", "set-default-source", "unload-module"]
    assert (pactl.sink, pactl.source) == ("real_sink", "real_source") and pactl.modules == []


def test_stale_module_is_unloaded_first_and_other_modules_left_alone():
    stale = ("7", "module-echo-cancel", f"aec_method=webrtc source_name={SOURCE_NAME} sink_name={SINK_NAME}")
    other = ("8", "module-echo-cancel", "source_name=someone_elses sink_name=theirs")
    unrelated = ("9", "module-loopback", f"sink_name={SINK_NAME}")
    pactl = FakePactl(sink=SINK_NAME, source=SOURCE_NAME, modules=[stale, other, unrelated])
    pactl.sinks.append(SINK_NAME)
    pactl.sources.append(SOURCE_NAME)
    AecSession(pactl).start()
    assert ["unload-module", "7"] in pactl.calls and ["unload-module", "8"] not in pactl.calls
    assert ["unload-module", "9"] not in pactl.calls
    assert pactl.calls.index(["unload-module", "7"]) < next(i for i, c in enumerate(pactl.calls) if c[0] == "get-default-sink")
    load = next(c for c in pactl.calls if c[0] == "load-module")
    assert "sink_master=real_sink" in load


def test_defaults_restored_only_if_still_ours():
    pactl = FakePactl()
    session = AecSession(pactl)
    session.start()
    pactl.sink = "user_picked_sink"
    pactl.calls.clear()
    session.stop()
    assert ["set-default-sink", "real_sink"] not in pactl.calls
    assert ["set-default-source", "real_source"] in pactl.calls
    assert pactl.sink == "user_picked_sink" and ["unload-module", "42"] in pactl.calls


def test_stop_is_idempotent_and_safe_before_start():
    pactl = FakePactl()
    session = AecSession(pactl)
    session.stop()
    assert pactl.calls == []
    session.start()
    session.stop()
    n = len(pactl.calls)
    session.stop()
    assert len(pactl.calls) == n


def test_stop_never_raises():
    pactl = FakePactl()
    session = AecSession(pactl)
    session.start()
    pactl.fail = "unload-module"
    session.stop()
    pactl.fail = None
    session = AecSession(pactl)
    session.start()
    pactl.fail = "get-default-sink"
    session.stop()


def test_partial_start_failure_cleans_up_and_raises():
    pactl = FakePactl()
    pactl.hide_names = True
    with pytest.raises(AecError, match="did not appear"):
        AecSession(pactl).start()
    assert ["unload-module", "42"] in pactl.calls and not any(c[0] == "set-default-sink" for c in pactl.calls)

    pactl = FakePactl(fail="set-default-source")
    with pytest.raises(AecError, match="refused"):
        AecSession(pactl).start()
    assert (pactl.sink, pactl.source) == ("real_sink", "real_source") and pactl.modules == []


def test_load_failure_means_module_unavailable():
    pactl = FakePactl(fail="load-module")
    with pytest.raises(AecError, match="module-echo-cancel unavailable"):
        AecSession(pactl).start()
    assert not any(c[0] == "unload-module" for c in pactl.calls)


def test_no_usable_default_refuses():
    with pytest.raises(AecError, match="no usable default"):
        AecSession(FakePactl(sink="")).start()


def test_missing_pactl_is_a_clear_error(monkeypatch):
    def gone(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(aec.subprocess, "run", gone)
    with pytest.raises(AecError, match="pactl not found"):
        AecSession().start()


def test_pactl_timeout_and_failure_are_errors(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired("pactl", 5)

    monkeypatch.setattr(aec.subprocess, "run", slow)
    with pytest.raises(AecError, match="timed out"):
        aec.pactl(["info"])
    monkeypatch.setattr(aec.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "boom"))
    with pytest.raises(AecError, match="boom"):
        aec.pactl(["info"])


def test_context_manager_stops_on_exception():
    pactl = FakePactl()
    with pytest.raises(ValueError):
        with AecSession(pactl):
            assert pactl.sink == SINK_NAME
            raise ValueError
    assert pactl.sink == "real_sink" and pactl.modules == []
