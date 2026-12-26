import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def finding(rule, path, line):
    return {
        "ruleId": rule,
        "locations": [{
            "physicalLocation": {
                "artifactLocation": {"uri": path},
                "region": {"startLine": line},
            }
        }],
    }


@pytest.fixture
def checker():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text(
        encoding="utf-8"
    )
    step = workflow.split("      - name: Check analysis results\n", 1)[1]
    script = step.split("          python - <<'PY'\n", 1)[1]
    return textwrap.dedent(script.split("\n          PY", 1)[0])


@pytest.mark.parametrize(
    ("results", "status", "stdout", "stderr"),
    [
        ([], 0, "CodeQL: 0 unreviewed finding(s)\n", ""),
        (
            [finding("example/rule", "src/example.py", 10)],
            1,
            "CodeQL: 1 unreviewed finding(s)\nexample/rule at src/example.py:10\n",
            "",
        ),
        (
            [
                finding("py/path-injection", "src/visual_atlas/app.py", 25),
                finding("py/path-injection", "src/visual_atlas/app.py", 303),
            ],
            0,
            "CodeQL: 0 unreviewed finding(s)\n",
            "",
        ),
        (None, 1, "", "No CodeQL SARIF output\n"),
        (
            [
                finding("py/path-injection", "src/visual_atlas/app.py", 25),
                finding("py/path-injection", "src/visual_atlas/app.py", 25),
            ],
            1,
            "CodeQL: 1 unreviewed finding(s)\npy/path-injection at src/visual_atlas/app.py:25\n",
            "",
        ),
    ],
    ids=["zero", "one", "baseline-only", "missing", "duplicate-baseline"],
)
def test_sarif_checker_reports_results(checker, tmp_path, results, status, stdout, stderr):
    if results is not None:
        (tmp_path / "analysis.sarif").write_text(
            json.dumps({"runs": [{"results": results}]}), encoding="utf-8"
        )

    completed = subprocess.run(
        [sys.executable, "-c", checker],
        env={**os.environ, "SARIF_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )

    assert completed.returncode == status
    assert completed.stdout == stdout
    assert completed.stderr == stderr
