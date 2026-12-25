"""Startpunkt: `visual-atlas` bzw. `python -m visual_atlas`."""
from __future__ import annotations

import argparse
import logging
import threading
import webbrowser


def main() -> None:
    import uvicorn

    from .api import create_app

    p = argparse.ArgumentParser(prog="visual-atlas", description="Visual Atlas – lokale Bildsammlung")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app()
    url = f"http://127.0.0.1:{a.port}"
    print(f"Visual Atlas läuft auf {url} (nur lokal erreichbar)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
