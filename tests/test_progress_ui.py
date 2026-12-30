"""Focused checks of the sync progress panel, using synthetic job snapshots."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest


APP_JS = Path(__file__).resolve().parents[1] / "src/visual_atlas/static/app.js"
NODE_SCRIPT = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const element = {classList: {toggle() {}}, setAttribute() {}};
global.document = {querySelector: () => element, addEventListener() {}};
global.window = {addEventListener() {}};
global.location = {hash: ""};
let source = fs.readFileSync(process.argv[1], "utf8");
source = source.replace(/\nboot\(\);\s*$/, "\n");
vm.runInThisContext(source);
const job = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(progressHtml(job));
"""

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for UI checks")


class PanelParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nodes = []
        self.stack = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": dict(attrs), "text": []}
        self.nodes.append(node)
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input",
                       "link", "meta", "param", "source", "track", "wbr"}:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.text.append(data)
        for node in self.stack:
            node["text"].append(data)


@pytest.fixture
def render():
    def render_job(**changes):
        job = {
            "state": "running", "running": True, "phase": "importing",
            "done": 5, "total": 10, "source_total": 1, "source_index": 1,
            "sources_completed": 0, "message": "Importiere Bilder",
            "stats": {"found": 10, "new": 2, "updated": 0, "skipped": 0,
                      "failed": 0, "moved": 0, "missing": 0, "embedded": 0,
                      "unreachable": [], "warnings": []},
        }
        job.update(changes)
        result = subprocess.run(
            ["node", "-e", NODE_SCRIPT, str(APP_JS)],
            input=json.dumps(job), capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stderr
        panel = PanelParser()
        panel.feed(result.stdout)
        panel.html = result.stdout
        panel.visible_text = " ".join(" ".join(panel.text).split())
        panel.bars = [node for node in panel.nodes
                      if node["attrs"].get("role") == "progressbar" or node["tag"] == "progress"]
        return panel
    return render_job


def accessible_name(panel, node):
    attrs = node["attrs"]
    if attrs.get("aria-label"):
        return attrs["aria-label"]
    ids = attrs.get("aria-labelledby", "").split()
    return " ".join(" ".join(item["text"]) for item in panel.nodes
                    if item["attrs"].get("id") in ids)


def progress_fraction(bar):
    attrs = bar["attrs"]
    value = attrs.get("aria-valuenow", attrs.get("value"))
    assert value is not None, "A determinate progressbar must expose its current value"
    minimum = float(attrs.get("aria-valuemin", 0))
    maximum = float(attrs.get("aria-valuemax", attrs.get("max", 100 if bar["tag"] != "progress" else 1)))
    current = float(value)
    assert minimum <= current <= maximum and maximum > minimum
    return (current - minimum) / (maximum - minimum)


def test_single_source_running_shows_one_accessible_step_bar_and_source_note(render):
    panel = render()

    assert len(panel.bars) == 1, "One source should not produce a redundant source progressbar"
    assert accessible_name(panel, panel.bars[0]).strip(), "Step progressbar needs an accessible name"
    assert progress_fraction(panel.bars[0]) == pytest.approx(0.5)
    assert re.search(r"quelle", panel.visible_text, re.I), "The source needs a subtle note"
    assert re.search(r"5\s*(?:/|von)\s*10", panel.visible_text)


def test_multiple_sources_distinguish_completed_count_from_current_index(render):
    panel = render(source_total=3, source_index=2, sources_completed=1)

    assert len(panel.bars) == 2, "Multiple sources need source and step progressbars"
    assert all(accessible_name(panel, bar).strip() for bar in panel.bars)
    assert sorted(progress_fraction(bar) for bar in panel.bars) == pytest.approx([1 / 3, 0.5], abs=0.005)
    assert re.search(r"1\s*(?:/|von)\s*3", panel.visible_text), "One source is finished"
    assert re.search(r"2\s*(?:/|von)\s*3", panel.visible_text), "The second source is current"
    assert re.search(r"(?:abgeschlossen|abgearbeitet|bearbeitet)", panel.visible_text, re.I), (
        "The completed source count must be identified separately from the index"
    )
    assert re.search(r"(?:aktuell|derzeit|quelle\s+2)", panel.visible_text, re.I)


@pytest.mark.parametrize(
    ("phase", "message", "label"),
    [
        ("importing", "Importiere /bilder", r"import"),
        ("embedding", "Suche vorbereiten", r"suche vorbereiten"),
        ("faces", "Indexiere Gesichter", r"gesicht"),
    ],
)
def test_known_phase_progress_identifies_work_and_counts_images(render, phase, message, label):
    panel = render(phase=phase, message=message)

    assert re.search(label, panel.visible_text, re.I)
    assert re.search(r"bild", panel.visible_text, re.I), (
        "The progress denominator counts images, including during face indexing"
    )
    assert len(panel.bars) == 1
    assert accessible_name(panel, panel.bars[0]).strip()
    assert progress_fraction(panel.bars[0]) == pytest.approx(0.5)


def test_unknown_phase_with_known_total_does_not_invent_image_units(render):
    panel = render(phase="future_phase", message="Verarbeitung")

    assert re.search(r"5\s*(?:/|von)\s*10", panel.visible_text)
    assert not re.search(r"bild", panel.visible_text, re.I)
    assert len(panel.bars) == 1
    assert accessible_name(panel, panel.bars[0]).strip()
    assert progress_fraction(panel.bars[0]) == pytest.approx(0.5)


@pytest.mark.parametrize("phase", ["embedding", "faces"])
def test_global_phases_do_not_present_lingering_source_index_as_current(render, phase):
    panel = render(
        phase=phase, message="Globale Verarbeitung", source_total=3,
        source_index=3, sources_completed=3,
    )

    assert re.search(r"suche vorbereiten" if phase == "embedding" else r"gesicht", panel.visible_text, re.I)
    assert not re.search(
        r"(?:aktuell|derzeit)[^·\n]{0,40}(?:quelle|3\s*(?:/|von)\s*3)",
        panel.visible_text, re.I,
    ), "The last source index is stale in global phases"
    assert not re.search(r"quelle\s+3\s*(?:/|von)\s*3", panel.visible_text, re.I)


@pytest.mark.parametrize(
    ("phase", "message"),
    [("scanning", "Durchsuche /bilder"), ("embedding", "Lade Embedding-Modell …")],
)
def test_unknown_denominator_is_indeterminate_while_running(render, phase, message):
    panel = render(phase=phase, message=message, done=0, total=0)

    assert len(panel.bars) == 1
    assert accessible_name(panel, panel.bars[0]).strip()
    attrs = panel.bars[0]["attrs"]
    assert "aria-valuenow" not in attrs and "value" not in attrs, (
        "Unknown work must not be announced as a numeric percentage"
    )
    assert not re.search(r"0\s*(?:/|von)\s*0|100\s*%", panel.visible_text)


@pytest.mark.parametrize(
    ("state", "running", "label", "cancel", "disabled"),
    [
        ("running", True, r"import", True, False),
        ("cancelling", True, r"wird abgebrochen", True, True),
        ("completed", False, r"abgeschlossen", False, False),
        ("cancelled", False, r"abgebrochen", False, False),
        ("failed", False, r"fehlgeschlagen", False, False),
    ],
)
def test_job_state_and_cancel_control_match_snapshot(render, state, running, label, cancel, disabled):
    panel = render(state=state, running=running)

    assert re.search(label, panel.visible_text, re.I)
    buttons = [node for node in panel.nodes if node["tag"] == "button"
               and node["attrs"].get("data-act") == "cancel"]
    assert bool(buttons) == cancel
    if buttons:
        assert ("disabled" in buttons[0]["attrs"]) == disabled


@pytest.mark.parametrize("state", ["cancelled", "failed", "completed"])
def test_terminal_unknown_step_does_not_invent_full_progress(render, state):
    panel = render(state=state, running=False, phase="scanning", done=0, total=0)

    assert not re.search(r"100\s*%", panel.visible_text)
    for bar in panel.bars:
        assert "aria-valuenow" not in bar["attrs"] and "value" not in bar["attrs"], (
            "A terminal state cannot supply a missing step denominator"
        )


def test_no_sources_does_not_claim_a_current_source(render):
    panel = render(source_total=0, source_index=0, sources_completed=0, phase="embedding", total=0)

    assert not re.search(r"quelle\s+0\s*(?:/|von)\s*0", panel.visible_text, re.I)
    assert len(panel.bars) <= 1


def test_idle_job_has_no_progress_panel(render):
    panel = render(state="idle", running=False)

    assert panel.html == ""


def test_unreachable_and_message_are_escaped_and_remain_visible(render):
    stats = {"found": 0, "new": 0, "updated": 0, "skipped": 0, "failed": 0,
             "moved": 0, "missing": 0, "embedded": 0,
             "unreachable": ["<offline>"], "warnings": ["<warning>"]}
    panel = render(message="<script>alert(1)</script>", stats=stats)

    assert not any(node["tag"] == "script" for node in panel.nodes)
    assert "<script>alert(1)</script>" in panel.visible_text
    assert "<offline>" in panel.visible_text and "<warning>" in panel.visible_text
    assert re.search(r"nicht erreichbar", panel.visible_text, re.I)

def test_face_progress_visible_and_separate_from_import_errors(render):
    stats = {"found": 896, "new": 0, "updated": 0, "skipped": 879, "failed": 17,
             "moved": 0, "missing": 0, "embedded": 0, "unreachable": [], "warnings": [],
             "faces": {"status": "partial", "total": 3, "indexed": 2, "already_current": 0,
                       "failed": 1, "retryable": 1, "errors": {"unreadable": 1}, "reason": None}}
    panel = render(state="completed", running=False, phase="faces", done=3, total=3, stats=stats)
    assert "Abgeschlossen mit Bildfehlern" in panel.visible_text
    assert "2 Bilder indexiert" in panel.visible_text
    assert "1 Bildfehler" in panel.visible_text
    assert "1 erneut versuchen" in panel.visible_text
    assert "Bilddatei konnte nicht gelesen werden: 1" in panel.visible_text
    assert "17 fehlerhaft" in panel.visible_text
    assert "3/3 Bilder" in panel.visible_text


def test_face_global_failure_does_not_present_all_images_as_processed(render):
    stats = {"found": 8, "new": 0, "updated": 0, "skipped": 8, "failed": 0,
             "moved": 0, "missing": 0, "embedded": 0, "unreachable": [], "warnings": [],
             "faces": {"status": "failed", "total": 3, "indexed": 1, "already_current": 0,
                       "failed": 0, "retryable": 0, "errors": {}, "reason": "database"}}
    panel = render(state="failed", running=False, phase="faces", done=1, total=3, stats=stats)
    assert "Gesichtsindexierung nicht abgeschlossen" in panel.visible_text
    assert "Der lokale Index konnte nicht gelesen oder gespeichert werden." in panel.visible_text
    assert progress_fraction(panel.bars[0]) == pytest.approx(1/3)
    assert "1/3 Bilder" in panel.visible_text
