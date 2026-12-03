import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_run_leak_fake_shows_bug_and_fix(tmp_path):
    out = tmp_path / "leak.json"
    proc = subprocess.run([sys.executable, str(SCRIPTS / "run_leak.py"), "--fake", "--out", str(out)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = {r["g"]: r for r in json.loads(out.read_text())["rows"]}
    assert rows[0.5]["cfg"]["off"]["false_per_min"] > 0
    assert rows[0.5]["cfg"]["on"]["false_per_min"] == 0
    assert all(r["cfg"][n]["yield"] == 1.0 for r in rows.values() for n in ("off", "on", "on+2+4"))
    assert all(r["cfg"]["half_duplex"]["false_per_min"] == 0 and r["cfg"]["half_duplex"]["yield"] == 0 for r in rows.values())
    data = json.loads(out.read_text())
    assert "synthetic leak model" in data["note"] and data["samples"]["replies_per_cell"] == 1
    assert "synthetic leak model" in proc.stdout
    assert rows[0.5]["headroom_dB"] is not None and rows[0.5]["headroom_dB"] > 0
