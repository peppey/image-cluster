# ADR 0002: Lokale Ausführung und Bildverarbeitung

- **Status:** Beschlossen; im aktuellen Python-Desktop-Verhalten implementiert.

## Kontext

Fotoatlas liest Bilder aus registrierten Ordnern, extrahiert Metadaten und
berechnet Bild-Embeddings. Die Architektur trennt UI, API, Synchronisierung,
Bildverarbeitung und lokale Datenbank.

## Entscheidung

Backend und Bildverarbeitung laufen auf dem Gerät, auf dem Fotoatlas gestartet
wird. Die Desktop-Anwendung bindet standardmäßig an `127.0.0.1`; LAN-Zugriff ist
ein ausdrücklich zu aktivierender Host-Modus mit TLS. Ein optionaler NAS-Cache
kann Embeddings gemeinsamer Quellen geräteübergreifend wiederverwendbar machen,
ändert aber nicht den lokalen Ausführungsort.

## Alternativen

- **Zentrale Verarbeitung auf einem Server:** nicht Teil der implementierten
  Desktop-Architektur. **Offene Frage:** Ob eine historische Bewertung
  stattfand, ist nicht dokumentiert.
- **Verarbeitung ausschließlich im Browser:** ebenfalls nicht die gewählte
  Desktop-Architektur; die UI kommuniziert mit dem lokalen Python-Backend.

## Konsequenzen

- Bildverarbeitung und Datenhaltung benötigen Ressourcen auf dem jeweiligen
  Gerät; optionale Modelle können dort verwendet werden.
- LAN-Clients greifen auf den Host zu; der LAN-Modus ist nicht der
  Standardbetrieb.
- Nur Embeddings gemeinsamer Quellen können durch den optionalen Cache auf ein
  anderes Gerät gelangen. Private Quellen und Gesichtsanalysen werden dadurch
  nicht zu gemeinsamem Anwendungszustand.

## Belege

- [Architektur: lokale UI, API und Verarbeitungsschichten](../ARCHITECTURE.md#L3-L15)
- [Lokaler Standard-Bind und expliziter LAN-Modus](../../src/visual_atlas/__main__.py#L18-L40)
- [Desktop-Server auf Loopback](../../src/visual_atlas/desktop.py#L13-L30)
- [Lokale Datenbank und Konfiguration](../ARCHITECTURE.md#L99-L108)
- [Optionaler Cache-Fallback auf lokale Berechnung](../ARCHITECTURE.md#L105-L111)

## Abgrenzung

Die bestehende Desktop-Anwendung ist das hier beschlossene Verhalten. Die
native Android-App in [PR #23](https://github.com/peppey/image-cluster/pull/23)
ist am 2026-12-27 ein offener Draft und nicht gemergt; sie wird hier nicht als
implementiertes Desktop-Verhalten behandelt.
