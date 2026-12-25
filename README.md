# Visual Atlas

Lokale, datenschutzfreundliche Verwaltung großer Bildsammlungen: Import mit inkrementeller Synchronisation,
lokale Bild-Embeddings, Bildübersicht mit Thumbnails. Semantische Suche, 2D-Clustering und Jahres-Slider sind
architektonisch vorbereitet (siehe [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

**Datenschutz:** Bilder und Embeddings verlassen den Rechner nie. Der Server bindet nur an `127.0.0.1`.
Das einzige Netzwerk-Ereignis ist der einmalige Download der *Modellgewichte* (nicht Ihrer Bilder) beim ersten
Einsatz von CLIP; danach läuft alles offline. Originalbilder werden ausschließlich gelesen.

## Installation

Voraussetzung: Python ≥ 3.10 (für den nativen Ordnerdialog `tkinter`, z. B. `apt install python3-tk`;
ohne Dialog kann der Pfad manuell eingegeben werden).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # Basis (mit einfachem Farb-Fallback-Modell)
pip install -e '.[clip]'         # + CLIP/SigLIP (torch + open_clip) für semantische Embeddings
```

Nur CPU, spart Platz: vorab `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
Für GPU (CUDA/Apple MPS) die passende torch-Variante installieren und in den Einstellungen „Gerät“ wählen
(`auto` erkennt CUDA/MPS, sonst CPU).

## Installer (Windows, macOS, Linux)

Fertige Installer baut der Workflow [`release.yml`](.github/workflows/release.yml) (GitHub Actions):
ein Tag `v*` pushen (`git tag v0.1.0 && git push --tags`) oder den Workflow manuell starten. Ergebnisse
(als Artefakte bzw. Release-Dateien):

| System | Datei | Installation |
|---|---|---|
| Windows | `VisualAtlas-<v>-windows-setup.exe` | Doppelklick (Installation pro Benutzer, kein Admin nötig) |
| macOS | `VisualAtlas-<v>-macos.dmg` | App in „Programme“ ziehen; nicht signiert → beim ersten Start Rechtsklick → Öffnen |
| Linux | `VisualAtlas-<v>-linux.tar.gz` | entpacken, `./install.sh` (Benutzerinstallation, Startmenü-Eintrag); für den Ordnerdialog `python3-tk` |

Die Installer enthalten Python, die UI und (Standard in CI) CLIP mit CPU-PyTorch → groß (mehrere hundert MB).
Die CLIP-Gewichte werden beim ersten Gebrauch einmalig geladen. Die App startet ein natives Fenster
(Windows/macOS; Linux öffnet den Standardbrowser). Daten und Konfiguration liegen außerhalb der App und bleiben
bei Deinstallation/Update erhalten. Lokal bauen: `pip install -e '.[build,desktop]' && pyinstaller packaging/visual_atlas.spec`.
Nicht enthalten: Code-Signierung/Notarisierung (Windows SmartScreen und macOS Gatekeeper zeigen Warnungen).

## Start

```bash
visual-atlas            # oder: python -m visual_atlas   (--port 8765, --no-browser)
```

Beim ersten Start Speicherort wählen (Datenbank, Embeddings, Thumbnails, Modelle, Logs). Danach unter
*Bildquellen* Ordner hinzufügen und synchronisieren.

Die Konfiguration liegt in `~/.config/visual-atlas/config.json` (Windows `%APPDATA%`, macOS
`~/Library/Application Support`; überschreibbar mit `VISUAL_ATLAS_CONFIG_DIR`).

## Bedienung

* **Dashboard:** Bildanzahl, Quellen, Embedding-Status, letzte Synchronisation, Sync-Button mit Fortschritt
  (gefunden / neu / aktualisiert / übersprungen / fehlerhaft), Abbrechen jederzeit; erneutes Starten setzt fort.
* **Bildquellen:** Ordner hinzufügen/entfernen (nur Index wird gelöscht), einzeln synchronisieren.
* **Bilder:** Thumbnail-Grid (Nachladen beim Scrollen), Filter nach Jahr/„Unbekannt“ und Dateiname, Lightbox.
* **Einstellungen:** Speicherort ändern (Kopieren mit Verifikation oder Verknüpfen), Speicherplatz, Modell,
  Gerät, Batchgröße, gezieltes Neu-Erstellen der Embeddings.

## Entwicklung

```bash
pip install -e '.[dev]' && pytest
```

Tests decken Import, Idempotenz, Änderungs-/Lösch-/Verschiebe-/Duplikaterkennung, Abbruch/Wiederaufnahme,
nicht erreichbare Quellen, Metadaten (EXIF), Speicherort-Migration und die HTTP-API ab. Sie nutzen einen
Zähl-Embedder und benötigen weder torch noch Netzwerk.

## Bekannte Grenzen der ersten Version

* Ohne `[clip]` wird das nicht-semantische Fallback-Modell `builtin-color` genutzt (UI warnt).
  Das CLIP-Backend ist implementiert, wurde in dieser Umgebung aber nicht mit echten Gewichten ausgeführt.
* Keine Dateisystem-Überwachung; Synchronisation wird manuell ausgelöst.
* Nur Authentifizierung durch Localhost-Bindung (+ Host-/Origin-Prüfung); nicht für Netzwerkbetrieb gedacht.
