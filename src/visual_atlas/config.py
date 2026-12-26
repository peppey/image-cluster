"""Persistente App-Konfiguration (liegt NICHT im Datenordner, damit dieser wechselbar ist)."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "cuda", "mps")


@dataclass
class AppConfig:
    storage_path: str | None = None
    device: str = "auto"  # Hardwarebeschleunigung: auto | cpu | cuda | mps
    model: str = "auto"  # auto | builtin-color | open_clip:<arch>:<pretrained>
    batch_size: int = 32
    workers: int = 4
    thumbnail_size: int = 320
    min_free_mb: int = 500
    lan_password_hash: str | None = None
    cluster_assignment_threshold: float | None = 0.92
    cluster_assignment_mode: str = "adaptive"


def default_config_dir() -> Path:
    override = os.environ.get("VISUAL_ATLAS_CONFIG_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "visual-atlas"


class ConfigStore:
    def __init__(self, directory: Path | None = None):
        self.path = (directory or default_config_dir()) / "config.json"
        self._lock = threading.Lock()
        self.config = self._load()

    def _load(self) -> AppConfig:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return AppConfig()
        except (OSError, ValueError) as exc:
            log.warning("Konfiguration unlesbar (%s) – starte mit Standardwerten", exc)
            return AppConfig()
        known = {f.name for f in fields(AppConfig)}
        config = AppConfig(**{k: v for k, v in raw.items() if k in known})
        if "cluster_assignment_mode" not in raw:
            config.cluster_assignment_mode = (
                "dbscan" if config.cluster_assignment_threshold is None else "manual"
            )
        elif config.cluster_assignment_mode not in ("adaptive", "manual", "dbscan"):
            log.warning("Unbekannter Cluster-Zuordnungsmodus – nutze adaptive Zuordnung")
            config.cluster_assignment_mode = "adaptive"
        return config

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self.config), indent=2), encoding="utf-8")
            os.replace(tmp, self.path)  # atomar
            if os.name != "nt":
                os.chmod(self.path, 0o600)
