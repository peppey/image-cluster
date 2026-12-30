"""Desktop-Startpunkt für die installierte App: lokaler Server + natives Fenster (Fallback: Browser)."""
from __future__ import annotations

import logging
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def _serve() -> tuple[object, str]:
    import uvicorn

    from .api import create_app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))  # freier Port, nur lokal
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(enable_native_reveal=True), log_config=None, log_level="warning"))
    threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/state", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    return server, url


def main() -> None:
    import os
    for name in ("stdout", "stderr"):  # Windows-GUI-Build hat keine Konsole
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    if len(sys.argv) > 1 and sys.argv[1] in ("--pick-folder", "--pick-file", "--pick-checksum"):  # Dialog im eingefrorenen Build
        from . import dialog
        if sys.argv[1] in ("--pick-file", "--pick-checksum"):
            mode = "--checksum" if sys.argv[1] == "--pick-checksum" else "--file"
            sys.argv = [sys.argv[0], mode, *sys.argv[2:]]
        else:
            sys.argv = [sys.argv[0], *sys.argv[2:]]
        raise SystemExit(dialog.main())

    logging.basicConfig(level=logging.INFO)
    server, url = _serve()
    try:
        import webview  # optional: pywebview
        webview.create_window("Fotoatlas", url, width=1280, height=840)
        webview.start()  # blockiert bis das Fenster geschlossen wird
    except Exception as exc:  # noqa: BLE001 – kein natives Webview verfügbar
        logging.getLogger(__name__).info("Kein natives Fenster (%s) – öffne Browser", exc)
        print(f"Visual Atlas läuft auf {url} – Strg+C beendet.")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    server.should_exit = True


if __name__ == "__main__":
    main()
