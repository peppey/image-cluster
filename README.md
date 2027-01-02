# Fotoatlas

Lokale, datenschutzfreundliche Verwaltung großer Bildsammlungen: Import mit inkrementeller Synchronisation,
lokale Bild-Embeddings, Bilderübersicht und semantische 2D-Cluster-Inseln.

**Datenschutz:** Bilder und Embeddings verlassen den Rechner nie. Der Standardstart bindet nur an `127.0.0.1`.
Das einzige Netzwerk-Ereignis ist der einmalige Download der *Modellgewichte* (nicht Ihrer Bilder) beim ersten
Einsatz von CLIP; danach läuft alles offline. Originalbilder werden ausschließlich gelesen. Es gibt keinen
Service Worker, keine externen Skripte/CDNs und kein Internet- oder Cloud-Backend.

## Installation

Voraussetzung: Python ≥ 3.10 (für den nativen Ordnerdialog `tkinter`, z. B. `apt install python3-tk`;
ohne Dialog kann der Pfad manuell eingegeben werden).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # Basis (mit einfachem Farb-Fallback-Modell)
pip install -e '.[clip]'         # + CLIP/SigLIP (torch + open_clip) für semantische Embeddings
pip install -e '.[faces]'        # optional: lokale Gesichtserkennung mit OpenCV
```

Nur CPU, spart Platz: vorab `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
Für GPU (CUDA/Apple MPS) die passende torch-Variante installieren und in den Einstellungen „Gerät“ wählen
(`auto` erkennt CUDA/MPS, sonst CPU).

## Desktop-Pakete: nur Test, keine Freigabe

**Keine Endnutzer-Distribution:** Der Dependency-Audit in [#21](https://github.com/peppey/image-cluster/pull/21)
meldet für Pillow 13.0.0 CVE-2026-137940 ohne verfügbaren Fix. Die Testpakete dürfen nicht verteilt werden.
Eine Freigabe erfordert einen behobenen und erneut geprüften Sicherheitsblocker sowie erfolgreiche Plattformtests.

[`release.yml`](.github/workflows/release.yml) ist ausschließlich ein manuell gestarteter Test-Build:
kein Tag-Trigger, Release oder Artefakt-Upload. Ein manueller Lauf kann kostenpflichtige Runner-Minuten verbrauchen.
Er baut `Fotoatlas-<Version>-windows-setup.exe` und `Fotoatlas-<Version>-macos.dmg`, ermittelt die Version
aus `pyproject.toml` und schreibt die SHA-256-Prüfsumme ins jeweilige Job-Log. Die Dateien verbleiben auf dem
flüchtigen Runner. Version 0.1.0 ist der aktuelle Projektstand, keine Freigabe. Die Abhängigkeiten sind nicht
festgeschrieben; bitreproduzierbare Builds und feste Paket-Prüfsummen sind noch nicht nachgewiesen.

Die Testpakete enthalten Python und die lokale Oberfläche, aber weder CLIP-Laufzeit noch Modellgewichte.
`builtin-color` ermöglicht einen Offline-Start, ist aber **nicht semantisch**. Ein reproduzierbarer,
lizenzrechtlich freigegebener Bereitstellungsweg für semantische Modelle und ein Modellimport für Desktop-Pakete
sind noch offen; keine Gewichte für diesen Test herunterladen oder bündeln. Die bestehenden optionalen
Gesichtsmodell-Funktionen sind damit ebenfalls nicht als Bestandteil des Testpakets zugesichert.

Windows SmartScreen und macOS Gatekeeper können nicht signierte bzw. nicht notarisierte Pakete blockieren.
Warnungen nicht pauschal umgehen: erst Herkunft und Prüfsumme über einen vertrauenswürdigen Kanal verifizieren
und nach Freigabe die Sicherheitsrichtlinien des jeweiligen Systems beachten. Signierung und Notarisierung
sind nicht eingerichtet. Das SVG-App-Symbol ist vorhanden, aber noch nicht als Windows-/macOS-Icon eingebunden.

### Offene synthetische Installationsprüfung

Der automatisierte `--packaging-smoke` prüft mit einem temporären Konfigurationsordner lokalen HTTP-Start,
UI, Status und Farbmodell-Fingerprint. Er prüft **keine** Installation, Fensterdarstellung oder Updates.
Linux-PyInstaller-Smoke wurde lokal ausgeführt; Windows und macOS wurden noch nicht ausgeführt.
Für jede Plattform nach Sicherheitsfreigabe in einer isolierten Test-VM ohne Privatdaten:

1. Version, Prüfsumme und Build-Abhängigkeiten festhalten, Paket auf unerwartete Gewichte, Benutzerpfade
   und Secrets untersuchen; Internet nach dem Build für den Starttest deaktivieren.
2. Unter Windows Installer per Doppelklick ausführen; unter macOS DMG öffnen und `Fotoatlas.app` nach
   „Programme“ ziehen. App per Doppelklick starten und sichtbares Fenster, Icon und lokale Oberfläche prüfen.
3. Einen neuen temporären Datenordner und ein selbst erzeugtes Testbild wählen, synchronisieren und eine
   erkennbare Einstellung ändern. App beenden und neu starten; Bild und Einstellung prüfen.
4. Dieselbe Version erneut installieren bzw. die App ersetzen, erneut starten und Daten sowie Einstellung
   vergleichen. Dies ist ein Wiederinstallations-Smoke, kein Nachweis eines Updates zwischen Versionen.
   Für ein echtes Update zusätzlich mit zwei freigegebenen Versionen wiederholen.
5. Deinstallieren bzw. App entfernen und prüfen, dass der separate Datenordner und die Konfiguration erhalten
   bleiben. Ergebnisse, Betriebssystemversion und Abweichungen protokollieren; Testdaten danach löschen.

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
* **Bilder:** Thumbnail-Grid (Nachladen beim Scrollen), Jahresfilter und Lightbox. „Bilder durchsuchen“
  durchsucht Bildinhalte mit dem aktiven lokalen Textmodell und vorhandenen Bild-Embeddings; alternativ lässt
  sich die Dateinamensuche auswählen. Themenbegriffe lassen sich mit lokal bestätigten Personen-IDs oder
  eindeutig benannten Personen kombinieren; bei mehrdeutigen Namen ist eine Auswahl erforderlich.
  Mehrere Personenfilter unterstützen AND/OR. Namen und Personenfilter werden nicht über LAN angeboten.
  Die Reihenfolge nach Ähnlichkeit ist keine Treffer-Garantie. Ohne semantisches Modell steht weiterhin die
  Dateinamensuche zur Verfügung.
* **Cluster:** semantische Inselkarte aus lokalen CLIP/SigLIP-Embeddings, Jahresfilter, Zoom/Schwenken und
  Auswahl einer Insel mit paginierten Fotos. Der adaptive Modus (Standard) schätzt pro Insel einen robusten
  Mindestwert aus dem 10%-Quantil der Ähnlichkeiten echter DBSCAN-Kernbilder und vergleicht Ausreißer mit
  höchstens 64 deterministisch gewählten Kernbildern statt nur mit einem globalen Mittelpunkt. Pro Kandidat
  werden die bis zu acht nächstgelegenen Inseln geprüft; die Ähnlichkeit ist der Mittelwert der bis zu drei
  nächsten Kernbilder. Der adaptive Grenzwert wird auf 0,65–0,92 begrenzt (bei kleinen Inseln Fallback 0,72);
  bei mehreren passenden Inseln muss der beste Treffer mindestens 0,03 besser sein. Bereits zugeordnete
  Bilder werden nie als neue Referenzen verwendet. Alternativ gibt es „Manueller Grenzwert“ (0,50–0,98) und „Nur
  DBSCAN“; Modus und Einstellung werden lokal gespeichert. Die Zähler zeigen Kernbilder, neue Zuordnungen
  sowie Ausreißer vor und nach der Zuordnung. Eine optionale, nur lokal verfügbare Diagnose zeigt aggregierte
  Quantile/Histogramme der Top-1-/Top-2-Ähnlichkeiten und Margins sowie Ablehnungsgründe; sie enthält keine
  Pfade, Bilder oder Rohvektoren. Die Karte lädt Inseln seitenweise und zeigt repräsentative Bilder sowie lokale
  Bildpunkte als Level-of-Detail. Beim Farb-Fallback wird ausdrücklich keine semantische Karte gezeigt.
  Bei zusätzlichen, klar unterscheidbaren Bildmotiven kann ein vorsichtiger Name wie „Möglich: Wald & Berge“
  entstehen, wenn mehrere Bilder jedes Motiv stützen. Solche Vorschläge sind keine sicheren Labels
  und liefern keine zusätzliche Evidenz für das Zusammenlegen von Themeninseln. Gleichstände, schwache
  oder zu verstreute Evidenz bleiben neutral. Die lokale Diagnose enthält aggregierte Gründe für
  die Namensvergabe; Modell-Embeddings und gespeicherte Layouts können weiterverwendet werden.
* **Einstellungen:** Speicherort ändern (Kopieren mit Verifikation oder Verknüpfen), Speicherplatz, Modell,
  Gerät, Batchgröße, gezieltes Neu-Erstellen der Embeddings und optionales LAN-Passwort.

## Optionale Personen

Die Gesichtserkennung ist standardmäßig ausgeschaltet und ersetzt weder CLIP noch die semantische Suche.
Für die optionale Funktion werden das Extra `faces` und zwei ONNX-Dateien für YuNet und SFace benötigt.
Visual Atlas bündelt keine Modellgewichte. In den lokalen Einstellungen kann jedes fehlende Modell nach
separater, ausdrücklicher Bestätigung direkt aus dem OpenCV Zoo geladen werden; es gibt keinen automatischen
Download. Manuelle lokale Importe bleiben verfügbar. Ein Download ändert die Aktivierung der
Gesichtserkennung nicht. Fotos, Gesichter, Namen und Embeddings werden nicht an den Anbieter übertragen;
Bildverarbeitung und Indexierung bleiben lokal.
Der Import öffnet native Dateiauswahlen und speichert nur bestätigte Modelle im privaten Modellordner.
Bekannte OpenCV-Zoo-Dateien werden mit fest hinterlegten SHA-256-LFS-Digests erkannt und geprüft:
YuNet `face_detection_yunet_2023mar.onnx` (`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`)
und SFace `face_recognition_sface_2021dec.onnx` (`0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`).
Die Digests und Größen wurden aus den Git-LFS-Zeigern der folgenden Dateien im OpenCV-Zoo-Commit
[`48b10fa505aeb51fbd127fc60a5c660040e823b7`](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7)
übernommen:

| Modell | Version | Größe | SHA-256 | Lizenz/Attribution | Fester HTTPS-Download |
| --- | --- | ---: | --- | --- | --- |
| YuNet | 2023mar | 232.589 Byte | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | MIT, Copyright 2020 Shiqi Yu | [OpenCV Zoo](https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) |
| SFace | 2021dec | 38.696.353 Byte | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0, Beitrag von Yaoyao Zhong | [OpenCV Zoo](https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) |

Die Lizenzen stehen in den jeweiligen Modellverzeichnissen ([YuNet](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/LICENSE),
[SFace](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/LICENSE)).
Der Dateiname allein genügt nicht. Für andere Modellversionen wählen Sie beim manuellen Import anschließend eine
unabhängig aus vertrauenswürdiger Quelle bezogene `sha256sum`-Datei aus einem anderen Ordner aus
(eine Zeile mit Digest und exakt dem Modell-Dateinamen); mitgelieferte Sidecar-Dateien werden nicht
akzeptiert. Die Anwendung folgt keinen Symlinks und prüft Modelltyp und Dateihash, bevor
die privaten Modellbytes an OpenCV übergeben werden. Prüfsummen belegen für sich genommen weder
Herkunft noch Lizenz; Trainerdaten und Rechte bleiben vorab selbst zu prüfen. Es werden keine Gewichte
gebündelt. Downloadfehler, Abbruch und Prüfsummenfehler lassen bereits ausgewählte Modelle unverändert;
unvollständige temporäre Dateien werden entfernt. Es gibt keine Telemetrie und keine Bild- oder
Gesichtsdatenübertragung.
Zuvor ausdrücklich importierte und privat registrierte Modelle können nach erneuter Prüfung automatisch
erkannt werden; ältere, nicht registrierte Modelleinstellungen bleiben erhalten, müssen aber vor der
Aktivierung erneut vertrauenswürdig importiert werden. Für die sicheren Buffer-Overloads wird
`opencv-python-headless>=4.13.0.92` benötigt. Auf POSIX-Systemen werden Datei-Deskriptoren,
Symlink-/Hardlink-Schutz und private Verzeichnisrechte verwendet; der Import ist damit nicht an Linux
`/proc/self/fd` gebunden. macOS wurde in der verfügbaren Linux-Umgebung nicht direkt ausgeführt und muss
auf einem Mac gegengeprüft werden. Windows bleibt deaktiviert, weil sichere ACL-Prüfungen hier nicht
implementiert sind. Vorhandene Rechte werden nicht automatisch geändert; Dateisystem-ACLs und
spätere Rechteänderungen müssen Betreiber weiterhin berücksichtigen.

Für selbst beschaffte Gewichte sind Herkunft, Integrität, Lizenz und gegebenenfalls kommerzielle Nutzbarkeit
vorher selbst zu prüfen. Dieses Projekt kann keine Lizenz oder kommerzielle Nutzbarkeit beliebiger Dateien
zusichern; nicht-kommerzielle InsightFace-Gewichte sind hierfür nicht vorgesehen.

Gesichter können übersehen oder verwechselt werden. Ähnlichkeitsvorschläge sind nicht kalibriert und keine
Identitätsfeststellung; Personen werden erst durch die Nutzerin oder den Nutzer bestätigt und benannt.
Für Vorschläge zählt die höchste Ähnlichkeit zu einem einzelnen, aktuellen, ausreichend guten
bestätigten Beispielfoto, nicht der Durchschnitt unterschiedlicher Aufnahmen. Ab zwei bestätigten
Beispielfotos mit unterschiedlichem Bildinhalt gibt es zusätzlich einen ausdrücklich unsicheren
Prüfbereich (Kosinusähnlichkeit mindestens 0,78 bei guter Kandidatenqualität, 0,82 bei leicht
geringerer Qualität; konkurrierende Personen müssen mindestens 0,15 Abstand haben).
Der bisherige strengere Bereich (mindestens 0,85/Abstand 0,10) bleibt erhalten. Alle
Vorschläge erfordern dieselbe ausdrückliche menschliche Entscheidung; sie sind nicht kalibriert,
kein Identitätsbeweis und keine automatisch bestätigte Zuordnung.
Optional kann in der Personenübersicht „Mehr unsichere Ähnlichkeitstreffer prüfen“ aktiviert werden.
Dann erscheinen zusätzliche, besonders unsichere Einzelvorschläge bereits ab einem bestätigten
Beispielfoto (Ähnlichkeit mindestens 0,72 bei guter Qualität, 0,82 bei leicht geringerer Qualität;
Abstand zu konkurrierenden Personen mindestens 0,18). In unbenannten Stapeln wird dieselbe breitere
Ähnlichkeit nur für vollständige, nicht mehrdeutige Gruppen zugelassen: Alle Paarvergleiche müssen
bestehen, höchstens ein Gesicht pro Bild, keine transitive Kettenbildung. Bei mehrdeutigen
Verbindungen bleibt es bei der bisherigen strengen Gruppierung. Der erweiterte Modus ist
nicht standardmäßig aktiv, nicht kalibriert und ändert nie bestätigte Personen oder Zuordnungen.
Unbekannte Gesichter erhalten keine gemeinsame künstliche Identität. Die Verwaltung bleibt auf dem Host.
Für die optionale Personenähnlichkeit zählen nur bestätigte Zuordnungen; ohne sichere Personeninformation
bleibt die Bildähnlichkeit semantisch.
Bei aktiviertem Personengewicht ist die Clusteransicht im LAN gesperrt; ohne Personengewicht bleibt sie
nach der bestehenden Anmeldung verfügbar.
In der Bildsuche können Themen mit lokal bestätigten Personen kombiniert werden, etwa „Strand mit Person
Anna“. Namen werden nur lokal exakt und ohne Beachtung der Groß-/Kleinschreibung aufgelöst; unbekannte oder
mehrdeutige Namen werden nicht automatisch identifiziert. Mehrere Personenfilter können als AND (alle
Personen) oder OR (mindestens eine Person) kombiniert werden. Die Personensuche ist im LAN gesperrt.

Der separate Index enthält sensible biometrische Merkmale und Namen, aber keine gespeicherten Gesichtsausschnitte.
Er bleibt lokal; Bilder und Gesichtsvektoren werden nicht an einen Dienst übertragen. Schützen Sie den
Datenordner einschließlich Datenbank, WAL-Dateien, Backups und früherer Speicherortkopien durch geeignete
Zugriffsrechte und gegebenenfalls Datenträgerverschlüsselung. Personen und Index können gelöscht werden;
Originalbilder bleiben unverändert. Eine Datenbanklöschung garantiert keine forensische Löschung aus
Dateisystem, WAL oder Backups; alte Kopien müssen separat entfernt werden.
Als fehlend markierte Bilder und ihre Gesichtsdaten bleiben für eine spätere Wiederherstellung erhalten.
Beim Entfernen einer Quelle werden ihre Gesichtsindexeinträge entfernt; eigenständig angelegte Personen
bleiben bestehen und können separat gelöscht werden. Nach erneuter Indexierung können gelöschte Gesichter
wieder erkannt werden.
In dieser Umgebung wurden keine echten Modellgewichte getestet; die synthetischen Tests belegen keine
Erkennungsqualität oder Fehlerraten für reale Personen. Für die Gesichtsanalyse sind einzelne Dateien
auf 128 MiB und 40 Millionen Pixel begrenzt.

## Mehrere Geräte und NAS

Fotoatlas speichert SQLite, Gesichter, Namen, Clusterlayouts, private Bildquellen und Einstellungen
auf jedem Gerät lokal. Bestehende Quellen werden beim Upgrade als lokale Quelle weitergeführt. NAS-
Ordner müssen ausdrücklich als gemeinsame Quelle angelegt werden. NAS-Originale werden nur gelesen.

Ein optionaler gemeinsamer Cache kann auf einer NAS-Freigabe liegen, ist aber standardmäßig read-only.
Ein Gerät erzeugt beim Hinzufügen einer gemeinsamen Quelle eine Kennung. Dieselbe Kennung muss beim
Hinzufügen derselben Quelle auf den anderen Geräten eingetragen werden; sie ist in der Quellenliste
sichtbar. Vergeben Sie keine privaten Namen als Kennung.

Nur ein ausdrücklich als Writer eingestelltes Gerät darf den Cache beschreiben. Der Cache enthält
Bild-Embeddings, keine Vorschaubilder, Gesichtsdaten, Personennamen oder Clusterlayouts. Nur
Einträge für ausdrücklich gemeinsame Quellen werden verwendet. Die gemeinsamen relativen Bildpfade
sind für alle Cache-Nutzer lesbar. Ein fehlender oder beschädigter Cache führt zur lokalen Berechnung.
Hashwerte erkennen Beschädigungen, authentifizieren aber keine Schreibenden: Der NAS-Ordner muss
über Zugriffsrechte vor nicht vertrauenswürdigen Änderungen geschützt werden.
Cache-Einträge aus früheren experimentellen Versionen können inkompatibel sein; in diesem Fall wird
lokal gerechnet. Der Cache ist kein Backup und enthält keine SQLite-Datenbank. Auf Plattformen ohne
sichere descriptor-relative Dateisystemzugriffe bleibt der Cache deaktiviert.

## Smartphone im selben Heimnetz (optional)

Der Standardstart bleibt ausschließlich lokal. LAN-Zugriff muss ausdrücklich eingeschaltet werden und benötigt
HTTPS sowie ein Passwort; ein ungeschützter Netzwerkmodus wird nicht angeboten. Speicherort, Ordnerauswahl,
Quellenverwaltung, Modellwechsel und Embedding-Löschen bleiben ausschließlich auf dem Host nutzbar.

1. Starten Sie Visual Atlas normal auf Windows, macOS oder Linux und öffnen Sie **Einstellungen → Sicherer
   Heimnetz-Zugriff**. Legen Sie auf dem Host ein einzigartiges Passwort mit mindestens 14 Zeichen fest.
   Gespeichert wird nur ein scrypt-Prüfwert, nicht das Passwort.
2. Richten Sie für einen festen privaten Hostnamen (z. B. `atlas.home`) ein TLS-Zertifikat ein, dessen SAN genau
   diesen Hostnamen und/oder die verwendete private IP enthält. Installieren Sie die Zertifizierungsstelle auf
   dem iPhone bzw. Android-Gerät und bestätigen Sie deren Fingerabdruck über einen vertrauenswürdigen lokalen
   Weg. Vertrauen Sie keinem Zertifikat, dessen Herkunft Sie nicht geprüft haben. Der private TLS-Schlüssel
   bleibt ausschließlich auf dem Host.
3. Erlauben Sie in der Host-Firewall den gewählten Port nur im privaten Netzwerkprofil. **Richten Sie im Router
   keine Portweiterleitung ein und aktivieren Sie kein UPnP für diesen Dienst.**
4. Beenden Sie den normalen Prozess und starten Sie ihn ausdrücklich mit TLS und dem genauen erlaubten Host.
   Beispiel für Windows PowerShell, macOS oder Linux (Pfade bei Bedarf anpassen):

   ```bash
   visual-atlas --lan --host 0.0.0.0 --port 8765 \
     --tls-cert /pfad/visual-atlas.pem --tls-key /pfad/visual-atlas-key.pem \
     --allow-host atlas.home
   ```

   Bei einem Port ungleich `443` ergänzt Visual Atlas den Port automatisch zur erlaubten URL. Für mehrere
   private Hostnamen kann `--allow-host` wiederholt werden. Hostnamen/Ports, die nicht ausdrücklich erlaubt
   wurden, werden abgewiesen. Der LAN-Modus startet nicht, wenn Passwort, TLS-Dateien oder Allowlist fehlen.
5. Verbinden Sie das Smartphone mit demselben privaten WLAN (oder einem von Ihnen kontrollierten privaten VPN),
   öffnen Sie die angezeigte `https://...`-URL in Safari/Chrome und melden Sie sich mit dem Passwort an.
   Installieren Sie auf iOS das geprüfte CA-Profil und aktivieren Sie dessen vollständiges Vertrauen unter
   **Einstellungen → Allgemein → Info → Zertifikatsvertrauenseinstellungen**. Auf Android installieren Sie
   das geprüfte CA-Zertifikat unter **Sicherheit → Verschlüsselung & Anmeldedaten**; die genaue Menübezeichnung
   hängt vom Hersteller ab. Öffnen Sie die App erst, wenn der Browser eine gültige HTTPS-Verbindung anzeigt.
6. Zum Abschalten den LAN-Prozess beenden und Visual Atlas wieder ohne `--lan` starten. Der Standardstart ist
   dann wieder ausschließlich localhost. Das Passwort kann zusätzlich lokal in den Einstellungen entfernt
   werden. Ein ausgeschalteter Host ist nicht erreichbar. Der Zugriff funktioniert nur im privaten WLAN/VPN;
   es gibt keine Internetfreigabe, Portweiterleitung, Cloud, Originalbild-Uploads oder Übertragung von Embeddings.

Jede LAN-Anfrage (einschließlich Vorschaubildern) benötigt eine gültige Sitzung. Die Sitzung ist zeitlich
auf 12 Stunden begrenzt, `HttpOnly`, `Secure` und `SameSite=Strict`; nach fünf Fehlversuchen pro Quell-IP wird
die Anmeldung für fünf Minuten begrenzt. Host- und Origin-Prüfungen bleiben aktiv. Verwaltungsfunktionen,
die Quellenpfade oder lokale Einstellungen preisgeben/verändern, sind localhost-only. Auch der Zugriff auf
Bilder erfolgt nur über registrierte Bild-IDs, niemals über Client-Pfade.
Es gibt weder PWA-Service-Worker noch automatisches Service-Worker-Caching privater Fotos.

Für Android/iOS und Desktop gelten dieselben lokalen Datenschutzgrenzen: Inhalte werden nur vom Host in das
private Netz gestreamt. Sie können die Cluster-Karte, Suche, Jahresfilter und Lightbox nutzen; administrative
Änderungen führen Sie weiterhin direkt am Host aus.

## Entwicklung

```bash
pip install -e '.[dev]' && pytest
# gezielte Cluster-/API-Regressionen und JavaScript-Syntax
pytest -q tests/test_clustering.py tests/test_api.py
node --check src/visual_atlas/static/app.js
```

Tests decken Import, Idempotenz, Änderungs-/Lösch-/Verschiebe-/Duplikaterkennung, Abbruch/Wiederaufnahme,
nicht erreichbare Quellen, Metadaten (EXIF), Speicherort-Migration, die HTTP-API, LAN-Authentifizierung und
synthetische semantische Cluster ab. Sie benötigen weder torch noch Netzwerk.
`tests/test_search.py` prüft synthetische Text-/Bildvektoren, Modellinkompatibilität, Top-k/Pagination,
Jahresfilter und Sortierung. `tests/test_face_integration.py` prüft „Strand mit Person Anna“ gegen bestätigte
lokale Zuordnungen, AND/OR, unbekannte und mehrdeutige Namen, `no-store` sowie die LAN-Sperre. Die Tests
verwenden keine echten CLIP-Gewichte oder privaten Bilder.

### Semantische Suche lokal validieren

Für eine Qualitätsprüfung ein lokal verfügbares CLIP-Modell installieren und seine Gewichte einmalig laden,
eine kleine, repräsentative Sammlung synchronisieren und eine getrennte Liste deutsch- und englischsprachiger
Suchanfragen mit unabhängig markierten relevanten Bildern vorbereiten. Darunter sollten auch Begriffe ohne
passendes Bild und Bilder mit nicht beschreibenden Dateinamen sein. Für jede Anfrage die ersten k Ergebnisse
mit den Markierungen vergleichen und Precision@k und Recall@k sowie die Zahl leerer/irrelevanter Ergebnisse
getrennt nach Sprache und Motiv berichten. Modellkennung, Version, k, Datenstand und Anfragen festhalten;
Ergebnisse nicht anhand derselben Sammlung nachträglich optimieren. Keine privaten Bilder hochladen.
CLIP-Modelle unterscheiden sich in ihrer Sprachunterstützung; insbesondere deutsche Anfragen können schlechter
funktionieren als englische. Ähnlichkeit ist weder eine kalibrierte Wahrscheinlichkeit noch ein Beweis, dass
ein Motiv vorhanden ist. Bei einer geänderten Modellversion oder Vektordimension müssen vorhandene
Bild-Embeddings über die Einstellungen explizit neu erstellt werden. Die bestehende Modellkennung und
Paketversion unterscheiden keine nachträglich ausgetauschten Gewichtsdateien: Auch nach einem solchen
Austausch müssen die Bild-Embeddings neu erstellt werden.

## Bekannte Grenzen der ersten Version

* Ohne `[clip]` wird das nicht-semantische Fallback-Modell `builtin-color` genutzt (UI warnt; keine semantischen
  Cluster oder Bildinhaltssuche). Das CLIP-Backend einschließlich Suche wurde in dieser Umgebung nicht mit echten
  Gewichten ausgeführt; synthetische Tests belegen keine Qualität für reale Bilder oder deutsche Texte.
* Deutsche CLIP-Anfragen und die Kombination semantischer Themen mit bestätigten Personen sind modell- und
  datenabhängig; synthetische Tests belegen keine Qualität für reale Bilder oder Identitäten.
* Cluster verwenden deterministisches DBSCAN auf Kosinusdistanz (Schwelle 0,72; mindestens 3 Bilder
  einschließlich des jeweiligen Bildes, für sehr kleine Stichproben 2). Danach werden ursprüngliche
  Ausreißer im adaptiven Modus gegen wenige eingefrorene DBSCAN-Kernbilder bewertet. Der robuste Grenzwert
  basiert auf einem intra-cluster Quantil, ist begrenzt und fällt für kleine Cluster auf 0,72 zurück; es gibt
  keine Kettenbildung durch bereits zugeordnete Ausreißer. Mehrdeutige Bilder mit weniger als 0,03 Abstand
  zum zweitbesten Kandidaten und isolierte Bilder bleiben Ausreißer. Im manuellen Modus gilt der einstellbare
  Cosinus-Grenzwert 0,50–0,98 und derselbe Margin; „Nur DBSCAN“ deaktiviert die zweite Stufe. Das Ergebnis
  ist kein Qualitätsversprechen; Diagnosewerte beschreiben nur die lokale Sammlung und garantieren keine
  semantische Zuordnungsqualität. Für Punkte innerhalb der Inseln
  wird PCA, für Cluster-Prototypen MDS und für globale Inselzentren kollisionsfreie Kreispackung genutzt. Ab mehr als
  512 Inseln nutzt die globale Projektion PCA als skalierbareren Fallback. Nicht zugeordnete Bilder bleiben
  einzelne Ausreißer. Die Dichte- und PCA-Heuristik kann bei stark überlappenden oder sehr ungleich dichten
  Bildthemen anders gruppieren als HDBSCAN/UMAP; bei sehr dichten Nachbarschaften werden pro Bild höchstens 64
  Schwellen-Nachbarn für die Graphausbreitung verwendet. Die Paarähnlichkeit bleibt quadratisch in der Anzahl
  der Embeddings, weshalb sehr große Bestände beim ersten Layout Zeit benötigen können. Ein CLIP-Embedding ist
  keine kuratierte Taxonomie. Die Karte wird lokal und deterministisch aus Layout-Algorithmusversion,
  aktivem Modell, Modellversion, Embedding-Inhalten, Zuordnungsschwelle und Algorithmusparametern berechnet
  und in SQLite gecacht; Änderungen daran invalidieren den Cache. Unveränderte Inselzentren werden bei Updates möglichst beibehalten. Eine
  Neuberechnung ist explizit möglich.
* Keine Dateisystem-Überwachung; Synchronisation wird manuell ausgelöst.
* LAN-Nutzung erfordert eine lokal vertrauenswürdige TLS-Zertifikatskette, ein starkes Passwort und eine
  gezielte Allowlist. Ohne `--lan` bleibt die Anwendung localhost-only.
