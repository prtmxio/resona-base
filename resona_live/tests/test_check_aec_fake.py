import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(tmp_path, *extra):
    proc = subprocess.run([sys.executable, str(SCRIPTS / "check_aec.py"), "--fake", "--seconds", "8", "--out", str(tmp_path / "a.json"), *extra],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_fake_raw_and_aec_runs_merge_into_one_numbers_only_json(tmp_path):
    out = run(tmp_path)
    assert "noise floor rms" in out and "dB vs floor" in out
    run(tmp_path, "--aec", "--warmup", "3")
    data = json.loads((tmp_path / "a.json").read_text())
    assert set(data) == {"raw", "aec"}
    assert data["raw"]["mean_db_vs_floor"] - data["aec"]["mean_db_vs_floor"] > 10
    assert len(data["raw"]["mic_per_s"]) == 8 and data["aec"]["warmup_s"] == 3
    assert not any(isinstance(v, str) for v in data["raw"].values())


def test_cold_aec_suppresses_less_than_warm(tmp_path):
    run(tmp_path, "--aec")
    cold = json.loads((tmp_path / "a.json").read_text())["aec"]
    run(tmp_path, "--aec", "--warmup", "3")
    warm = json.loads((tmp_path / "a.json").read_text())["aec"]
    assert cold["mic_per_s"][0]["rms"] > warm["mic_per_s"][0]["rms"]


def test_real_mode_without_reply_file_is_a_clear_exit(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPTS / "check_aec.py"), "--reply", str(tmp_path / "nope.npy")],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 1 and "not found" in proc.stderr


def test_aec_flag_rejected_with_fake_in_the_runners():
    for script in ("run_l2.py", "run_l3.py"):
        proc = subprocess.run([sys.executable, str(SCRIPTS / script), "--fake", "--aec", *(["--trials", "1"] if script == "run_l2.py" else ["--auto"])],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 2 and "--aec" in proc.stderr
