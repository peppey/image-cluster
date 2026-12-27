import os
from pathlib import Path
import subprocess
import sys


def test_packaging_smoke_is_isolated(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / "existing-config"
    config.mkdir()
    sentinel = config / "config.json"
    sentinel.write_text('{"model": "untouched"}', encoding="utf-8")
    env = {**os.environ, "VISUAL_ATLAS_CONFIG_DIR": str(config)}
    subprocess.run(
        [sys.executable, str(root / "packaging" / "entry.py"), "--packaging-smoke"],
        cwd=root, env=env, check=True, timeout=30,
    )
    assert sentinel.read_text(encoding="utf-8") == '{"model": "untouched"}'
