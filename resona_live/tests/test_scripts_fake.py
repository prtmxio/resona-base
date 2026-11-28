import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_fake(script, tmp_path, *extra, env=None, stdout=False):
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--fake", "--out", str(out), *extra],
        capture_output=True, text=True, timeout=60, env={**os.environ, **(env or {})},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    return (data, proc.stdout) if stdout else data


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_contention_fake(tmp_path):
    data = run_fake("bench_contention.py", tmp_path)
    assert isinstance(data["verdict"], str) and data["verdict"]
    assert data["summary"]["A"]["n"] > 0 and data["summary"]["B"]["n"] > 0
    assert data["summary"]["B"]["llm_sentences_per_call"] > 0


def test_run_l1_fake(tmp_path):
    data = run_fake("run_l1.py", tmp_path, "--repeats", "1", "--target-chars", "30")
    assert set(data["aggregate"]) == {"sentence", "chunk"}
    for mode, turns in data["turns"].items():
        assert turns and all(t["ttfa_ms"] is not None and t["stages_ms"] for t in turns)
        assert all("gaps_ms" in t and "gap_kinds" in t for t in turns)
    assert data["aggregate"]["chunk"]["chunks_per_reply_median"] > data["aggregate"]["sentence"]["chunks_per_reply_median"]
    assert any(t["gaps_ms"] for turns in data["turns"].values() for t in turns)


def test_run_l1_fake_rejects_device(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_l1.py"), "--fake", "--sink", "device"], capture_output=True, text=True
    )
    assert proc.returncode != 0


def test_bench_contention_dead_llm_is_invalid(tmp_path):
    data, out = run_fake("bench_contention.py", tmp_path, env={"FAKE_LLM_DIES": "1"}, stdout=True)
    assert data["verdict"].startswith("invalid")
    assert "within noise" not in data["verdict"]
    assert data["summary"]["B"]["invalid"] == 12
    assert "WARNING" in out and "FAKE" in out


def test_bench_contention_slower_b(tmp_path):
    data = run_fake("bench_contention.py", tmp_path, env={"FAKE_B_SLOW": "1"})
    assert data["verdict"].startswith("B slower by")


def test_sentence_starts_skips_empty_sentence():
    m = load_script("run_l1")
    assert m.sentence_starts(["a b", "c", "d"], ["a b", "", "c", "d"]) == {0, 1, 2}
    assert m.sentence_starts(["a", "b"], ["", "a", "b"]) == {0, 1}


def test_turn_row_flags_negative_wait():
    m = load_script("run_l1")
    ev = [(1.0, "speech_end", 0, None), (0.9, "turn_end", 0, None), (1.1, "transcript", 0, "hi there"),
          (1.2, "llm_text", 0, "x"), (1.3, "tts_audio", 0, 5), (1.0, "sentence", 0, "Hello world."),
          (1.0, "render", 0, ("Hello world.", True))]
    row = m.turn_row("sentence", 0, ev, {"first_audio": 1.4, "gaps_ms": [], "n_gaps": 0, "underflows": 0})
    assert row["early_turn_end"] and row["stages_ms"]["wait"] < 0
    assert row["first_sentence_chars"] == 12 and row["first_sentence_words"] == 2 and row["n_sentences"] == 1


def test_ttfa_target_selection():
    m = load_script("run_l1")
    assert m.ttfa_targets((0.557, [0.3, 0.7])) == [3600]
    assert m.ttfa_targets((0.3, [0.2, 0.4])) == [3300]
    assert m.ttfa_targets(None) == [3300, 3600]


def test_paired_diffs_and_order():
    m = load_script("run_l1")
    rows = [{"mode": "sentence", "turn": 0, "rep": 0, "ttfa_ms": 3000.0}, {"mode": "chunk", "turn": 0, "rep": 0, "ttfa_ms": 2000.0},
            {"mode": "sentence", "turn": 0, "rep": 1, "ttfa_ms": 3100.0}, {"mode": "chunk", "turn": 0, "rep": 1, "ttfa_ms": 2300.0},
            {"mode": "sentence", "turn": 1, "rep": 0, "ttfa_ms": 3000.0}]
    assert m.paired_diffs(rows) == [-1000.0, -800.0]
    assert m.bootstrap_median_ci([-1000.0, -800.0]) == m.bootstrap_median_ci([-1000.0, -800.0])
    assert m.mode_order(["sentence", "chunk"], 0) == ["sentence", "chunk"]
    assert m.mode_order(["sentence", "chunk"], 1) == ["chunk", "sentence"]
