"""Startpunkt: `visual-atlas` bzw. `python -m visual_atlas`."""
from __future__ import annotations

import argparse
import ipaddress
import logging
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlparse


def main() -> None:
    import uvicorn

    from .api import create_app

    p = argparse.ArgumentParser(prog="visual-atlas", description="Visual Atlas – lokale Bildsammlung")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--lan", action="store_true", help="HTTPS-LAN-Zugriff ausdrücklich aktivieren")
    p.add_argument("--tls-cert", help="TLS-Zertifikat (für --lan erforderlich)")
    p.add_argument("--tls-key", help="TLS-Privatschlüssel (für --lan erforderlich)")
    p.add_argument("--allow-host", action="append", default=[],
                   help="Explizit erlaubter HTTPS-Host, ggf. mit Port (wiederholbar)")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    try:
        bind_is_local = a.host.lower() == "localhost" or ipaddress.ip_address(a.host).is_loopback
    except ValueError:
        bind_is_local = False
    if not a.lan and not bind_is_local:
        p.error("Ein nicht-lokaler Bind-Host benötigt --lan.")
    if a.lan:
        if bind_is_local:
            p.error("--lan benötigt einen nicht-lokalen --host, z. B. 0.0.0.0.")
        if not a.tls_cert or not a.tls_key or not Path(a.tls_cert).is_file() or not Path(a.tls_key).is_file():
            p.error("--lan benötigt vorhandene Dateien für --tls-cert und --tls-key.")
        if not a.allow_host:
            p.error("--lan benötigt mindestens ein --allow-host.")
        allowed_hosts = []
        for value in a.allow_host:
            host = value.strip().lower()
            parsed = urlparse("//" + host)
            try:
                port = parsed.port
            except ValueError:
                p.error(f"Ungültiger --allow-host: {value}")
            if not parsed.hostname or parsed.netloc != host or parsed.path:
                p.error(f"Ungültiger --allow-host: {value}")
            if port is not None and port != a.port:
                p.error(f"Port in --allow-host muss dem Server-Port {a.port} entsprechen.")
            if port is None and a.port != 443:
                host = f"{host}:{a.port}"
            allowed_hosts.append(host)
    else:
        allowed_hosts = []
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .app import AppContext
    ctx = AppContext()
    app = create_app(ctx, lan_enabled=a.lan, allowed_hosts=allowed_hosts)
    url = (f"https://{allowed_hosts[0]}" if a.lan else f"http://127.0.0.1:{a.port}")
    if a.lan:
        print("Visual Atlas läuft im abgesicherten HTTPS-Heimnetzmodus:")
        for host in allowed_hosts:
            print(f"  https://{host}")
        print("Kein Internetzugriff oder keine Portweiterleitung; LAN-Passwort ist erforderlich.")
    else:
        print(f"Visual Atlas läuft auf {url} (nur lokal erreichbar)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning",
                ssl_certfile=a.tls_cert if a.lan else None,
                ssl_keyfile=a.tls_key if a.lan else None)


if __name__ == "__main__":
    main()
