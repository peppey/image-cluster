# Fotoatlas

Lokale, datenschutzfreundliche Verwaltung großer Bildsammlungen: Import mit inkrementeller Synchronisation,
lokale Bild-Embeddings, Bilderübersicht und semantische 2D-Cluster-Inseln.

**Datenschutz:** Bilder und Embeddings verlassen den Rechner nie. Der Standardstart bindet nur an `127.0.0.1`.
Das einzige Netzwerk-Ereignis ist der einmalige Download der *Modellgewichte* (nicht Ihrer Bilder) beim ersten
Einsatz von CLIP; danach läuft alles offline. Originalbilder werden ausschließlich gelesen. Es gibt keinen
Service Worker, keine externen Skripte/CDNs und kein Internet- oder Cloud-Backend.

## Installation

Für Quell-/pip-Installationen: Python ≥ 3.11. Python 3.10 hat laut
[offiziellem CPython-Status](https://peps.python.org/pep-0619/#lifespan) am 1. Oktober 2026 das
Support-Ende erreicht. Für den nativen Ordnerdialog wird `tkinter` benötigt, z. B.
`apt install python3-tk`; ohne Dialog kann der Pfad manuell eingegeben werden. Vorgefertigte
Installer bringen Python mit und benötigen keine separate Python-Installation.

Für ein Upgrade aus einer Python-3.10-Umgebung Python 3.11+ installieren und eine neue virtuelle
Umgebung anlegen; eine bestehende 3.10-Umgebung kann Fotoatlas nicht aktualisieren. Die lokalen
App-Daten bleiben beim Wechsel der Umgebung erhalten. NAS-Speicherorte ändern die Python- oder
Betriebssystemanforderungen des ausführenden Geräts nicht.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # Basis (mit einfachem Farb-Fallback-Modell)
pip install -e '.[clip]'         # + CLIP/SigLIP (torch + open_clip) für semantische Embeddings
pip install -e '.[faces]'        # optional: lokale Gesichtserkennung mit OpenCV
```

Die Basisinstallation fordert Pillow ≥13.0.0; das optionale `clip`-Extra fordert PyTorch ≥2.13.0.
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

### CI und Dependabot

`CI` läuft bei Pull Requests und Pushes auf `main`: Die vollständige Suite läuft unter Linux
mit Python 3.11–3.14 und unter macOS mit 3.12. Windows führt den synthetischen
API-/UI-Smoke-Test aus; die Face-Integration setzt POSIX-Dateirechte voraus. Linux/macOS
installieren das Face-Extra und prüfen die OpenCV-Buffer-Overloads mit synthetischen,
absichtlich ungültigen ONNX-Bytes; echte Modelle werden nicht benötigt. Node prüft die
JavaScript-Syntax und führt die bestehenden UI-Tests aus. Es gibt keinen konfigurierten Linter
oder Type-Checker. Es werden weder Modelle noch private Bilder, NAS oder Secrets benötigt.
Ein Release-Build findet hier nicht statt.

Die Testjobs installieren `.[dev,faces]` auf Linux/Python 3.11–3.14 und macOS/Python 3.12;
Windows führt den API-/UI-Smoke-Test aus. Der fail-closed Dependency-Audit installiert und
prüft alle Extras (`dev,faces,clip,build,desktop`) unter Linux/Python 3.11–3.14 sowie
macOS- und Windows/Python 3.12. Plattformmarker schließen das Desktop-Extra auf Linux aus.
Für offizielle PyTorch-CPU-Wheels wird das lokale `+cpu`-Build-Suffix nur für den
Advisory-Abgleich auf die zugrunde liegende PyTorch-Version normalisiert; `pip-audit --strict`
schlägt bei übersprungenen Abhängigkeiten fehl. Der Audit installiert den Projekt-Build ohne
isolierte Build-Umgebung und erfasst auch `pip` und `setuptools` mit `pip freeze --all`;
die Paketnamen werden mit `pip list` abgeglichen. Temporäre Build-Umgebungen anderer
Abhängigkeiten sind damit nicht erfasst. Mangels Lockfile sind Versionen und transitive
Abhängigkeiten nicht reproduzierbar festgeschrieben.
Dies ersetzt keine Änderungskontrolle durch GitHub Dependency Review. Der Secret-Scan prüft
getrackte Dateien ohne Fundinhalte auszugeben; drei ausdrücklich synthetische Testpasswörter
sind exakt ausgenommen. CodeQL analysiert Python und JavaScript; SARIF bleibt wegen
`contents: read` lokal im Job, Ergebnisse werden nicht in GitHub Code Scanning hochgeladen.
Der Check lässt jeden neuen/unbekannten Fund fehlschlagen. Zwei bestehende `py/path-injection`-
Meldungen in `src/visual_atlas/app.py:25,303` sind präzise nach Query, Datei und Zeile
ausgenommen: Die Pfade sind lokale Verwaltungswerte, werden validiert und die Endpunkte sind
nicht über LAN erreichbar. Bei Änderungen an diesen Stellen die Ausnahme erneut prüfen und
entfernen, sobald nicht mehr benötigt. Andere CodeQL-Funde müssen untersucht werden.

CodeQL benötigt auf privaten Repositories die entsprechende GitHub-Code-Security-Lizenz;
Runner-Minuten, Plattformverfügbarkeit und Dependabot-/Security-Funktionen hängen vom
GitHub-Plan und den Repository-Einstellungen ab. Fehlende Berechtigung, Netzwerk oder
Audit-Dienst führen zum Fehler, nicht zum Überspringen. Dependabot prüft wöchentlich `pip`
und GitHub Actions; Minor-/Patch-Updates sind gruppiert, Major-Updates bleiben einzeln.
Es gibt keinen Auto-Merge. `release.yml` bleibt unabhängig und unverändert.

**Vorschlag für Branch Protection/Rulesets** (durch den Repository-Eigentümer, nicht automatisch):
Für `main` Pull Requests und die beiden Statuschecks **`Quality Gate - Tests`** und
**`Quality Gate - Security`** als erforderlich konfigurieren; optional aktuelle Branches und
Review-Freigaben verlangen. Zuerst erfolgreiche Läufe und die Verfügbarkeit der Security-Dienste
prüfen, da sonst auch Plan-/Berechtigungsprobleme das Mergen blockieren. Check-Namen allein
schützen ihre Workflow-Definition nicht: Änderungen an `.github/workflows/**` und der
Security-Konfiguration durch vertrauenswürdige Code-Owner-Reviews und passende Rulesets
absichern; Umgehungsrechte entsprechend einschränken. Für bestehende
Release-Sicherheitsrisiken und optionale Abhängigkeiten ist eine separate Prüfung nötig.

#### Bekannter Dependency-Audit-Befund: Pillow

Fotoatlas unterstützt Python ab 3.11, da Python 3.10 laut offiziellem CPython-Status am
1. Oktober 2026 das Support-Ende erreicht hat. Pillow 13.0.0 verlangt ebenfalls Python ≥3.11.
Die direkte Abhängigkeit verlangt nun `pillow>=13.0.0`; dadurch fallen die 42 zuvor
Python-3.10-spezifischen Pillow-Fundstellen weg. Die weiterhin offene CVE-2026-137940 /
GHSA-rr9w-vmjp-9cg9 betrifft laut Advisory dennoch **alle Pillow-Versionen bis einschließlich
13.0.0**. Am 26.12.2026 listen PyPI und GitHub 13.0.0 als neueste stabile Version; das
Advisory hat keine gepatchte Release-Version. Der Fehlerfix ist zwar im Pillow-Upstream in
Commit `f1d7ae1` (PR #10641) enthalten, aber noch nicht als stabile Version veröffentlicht.
Es wird weder eine Advisory-Ausnahme hinzugefügt noch ein ungeprüfter Git-Snapshot verwendet;
der Security-Gate bleibt deshalb für diesen bekannten Befund rot.

Im Remote-Lauf `51971834858` installierte der PyTorch-CPU-Index für `torch` zunächst
`setuptools 78.1.0`, das mehrere Advisories einschließlich GHSA-xmj3-9gf7-h52w betrifft.
Der Projekt-Build sowie die Extras `clip` und `build` verlangen nun `setuptools>=84.1.0`;
im Audit wird es vor PyTorch aus PyPI installiert. Der bestehende Release-Workflow installiert
das `build`-Extra, löst seine Pakete aber separat und ohne Security-Gate auf; eine Prüfung des
tatsächlichen Release-Umfelds bleibt erforderlich.

Das `clip`-Extra verlangt PyTorch ≥2.13.0, die veröffentlichte Korrektur für GHSA-rrmf-rvhw-rf47
(torch.jit.script-Speicherkorruption bis einschließlich 2.12.1). `pip-audit` meldet außerdem
PYSEC-2026-139 / CVE-2026-4538 für torch 2.10.0; bei 2.13.0 und 2.16.0 meldet es keine
PyTorch-Advisories. Fotoatlas ruft `torch.jit.script` selbst nicht auf; die Mindestversion
verhindert dennoch die Installation der bekannten betroffenen Releases. CPU-Wheels werden auf
Linux und Windows vom offiziellen PyTorch-CPU-Index installiert; macOS verwendet die reguläre
PyPI-Ausgabe.

Die konkrete CVE benötigt eine `ImageMath`-Division oder -Modulooperation auf einem
`I`-Bild mit dem Sonderfall `INT32_MIN / -1` beziehungsweise `% -1`. Fotoatlas verwendet
Pillow zum Öffnen, Konvertieren und Verkleinern von Bildern, importiert oder verwendet aber
`PIL.ImageMath` nirgends. Damit ist dieser konkrete Absturzpfad im aktuellen Anwendungscode
nicht erreichbar; andere Pillow-Funktionen dekodieren weiterhin nicht vertrauenswürdige lokale
Bilddateien und können unabhängig davon eigene Risiken haben. Der Audit bleibt fehlerschließend.
Nach einem stabilen Pillow-Fix muss die Mindestversion aktualisiert und der Audit wiederholt
werden; Pillow 13.0.0 darf nicht als CVE-gepatcht interpretiert werden.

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
