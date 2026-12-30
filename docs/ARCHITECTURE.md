# Architektur und Entscheidungen

## Überblick

```
static UI (HTML/JS)  ──HTTP/JSON (localhost; optional HTTPS LAN)──►  api.py (FastAPI)
                                                    │
                                              app.py (AppContext: Config, Speicherortwechsel, Quellen)
                    ┌───────────────┬───────────────┼────────────────┬───────────────┐
                 sync.py        scanner.py      imaging.py     embeddings/       storage.py
          (Import, Diff, Jobs)  (Dateibaum)   (Hash, EXIF)   (Modelle, Pipeline) (Prüfung, Migration)
                    └───────────────┴──────► db.py (SQLite, Repository) ◄──── thumbnails.py
                                                                   ▲
                                                           clustering.py
                                                   (DBSCAN, PCA, MDS, lokaler Cache)
```

Schichten sind über schmale Schnittstellen getrennt: UI kennt nur die API; `sync` kennt `Repository`,
`ThumbnailStore` und eine `ImageEmbedder`-Factory; Modelle kennen weder DB noch Dateisystem-Layout.

## Getrennte Folgeaufträge aus dem Nutzertest

- **„Im Ordner anzeigen“:** Die sichere Integration für Finder und Explorer separat prüfen. Nur die autorisierte
  lokale Desktop-App darf bereits indexierte und weiterhin verfügbare Bilder anzeigen; LAN, Remote und die
  synthetische Demo bleiben ausgeschlossen. Keine freien Pfade entgegennehmen oder Originaldateien verändern.
- **Organische Themenkarte:** Bestehende Layout-Algorithmen und frühere Stände getrennt untersuchen; die
  Reihen-Anordnung wurde auch in einer älteren Desktop-Version ohne Hauptcluster beobachtet, ihre Ursache ist
  nicht verifiziert. Synthetische Demo, Fallback und reale semantische Geometrie unterscheiden. Hauptthemen,
  Drilldown, Ausreißer, Filter und Tastaturbedienung erhalten; Bildpunkte und Skalierung separat prüfen.

## Entscheidungen

| Thema | Entscheidung | Begründung |
|---|---|---|
| Plattform | Python-Backend + lokale Web-UI (kein Electron) | Bester Zugang zu ML-Ökosystem (torch/open_clip), kein Build-Schritt, UI-Bibliothek nicht nötig; Ordnerdialog via tkinter-Subprozess. |
| Datenbank | SQLite (WAL), thread-lokale Verbindungen | Null-Admin, transaktional, robust bei Abbruch, ausreichend für 10⁵–10⁶ Bilder. |
| Embedding-Speicher | `embeddings`-Tabelle, PK `(image_id, model_id)`, float32-BLOB, L2-normalisiert | Eindeutige Verknüpfung Bild↔Embedding↔Modell, atomar mit Metadaten, mehrere Modelle parallel, FK-Cascade. Für größere Mengen lädt `Repository.load_matrix` eine NumPy-Matrix; ein ANN-Index (FAISS/hnswlib) kann später daraus aufgebaut und im Datenordner abgelegt werden. |
| Modell | Standard: OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`, 512 Dim.); SigLIP wählbar | Gemeinsamer Bild-/Textraum → Freitextsuche und Ähnlichkeitssuche mit demselben Modell; B/32 ist auf CPU brauchbar schnell. Optionale Abhängigkeit, damit die Basisinstallation klein bleibt. Fallback `builtin-color` (nicht semantisch) hält App und Tests ohne torch lauffähig. |
| Modellwechsel | `models`-Tabelle (id, Name, Version); Embeddings pro Modell | Wechsel erzeugt nur fehlende Embeddings des neuen Modells; alte bleiben; gezieltes Löschen/Neu-Erstellen über API/UI. |
| Sprache der UI | Deutsch | Entspricht der Aufgabenstellung. |
| Semantische Karte | Cosine-DBSCAN, PCA innerhalb einer Insel, MDS der Insel-Prototypen und deterministisches Circle-Packing | Keine neue Modellabhängigkeit; nutzt ausschließlich gespeicherte normalisierte CLIP/SigLIP-Bildvektoren. Der Farb-Fallback wird nicht als semantisch ausgegeben. |

## Synchronisation (`sync.py`)

1. **Scan** (`scanner.py`): rekursiv, nur unterstützte Endungen, Symlink-Ordner werden nicht verfolgt.
2. **Diff** gegen DB per Pfad + Größe + mtime. Unverändert → übersprungen (kein Hash, kein Öffnen).
3. **Geänderte/neue Dateien** (parallel, `workers`): SHA-256, Metadaten, Thumbnail. Hash gleich → nur Zeitstempel
   aktualisiert (kein Re-Embedding). Hash anders → Metadaten aktualisieren, Embeddings verwerfen.
4. **Verschoben/umbenannt:** Neuer Pfad mit gleichem Hash wie eine verschwundene/fehlende Datei → gleiche Bild-ID,
   Embedding bleibt.
5. **Duplikate:** gleicher Hash → eigener Bilddatensatz, Embedding wird kopiert (`reuse_embeddings`), nicht neu berechnet.
6. **Fehlend:** Erst nach vollständigem, nicht abgebrochenem Scan werden unbekannte Pfade `missing`. Ist die Quelle
   nicht erreichbar oder ein Unterordner nicht lesbar, wird **nichts** als fehlend markiert (Netzlaufwerke).
7. **Embeddings:** Batches (`batch_size`), pro Batch committed. Abbruch/Absturz verliert höchstens einen Batch; der
   nächste Lauf holt „Bilder ohne Embedding für das aktive Modell“ nach → natürliche Wiederaufnahme und Idempotenz.
8. `sync_runs` protokolliert Läufe; beim Start werden hängengebliebene Läufe als `interrupted` markiert.

Importierte Datensätze werden pro Chunk (64) transaktional geschrieben. Defekte Bilder erhalten `status='error'`
und werden nur bei Änderung erneut versucht.

## Metadaten

Aufnahmedatum: EXIF `DateTimeOriginal` → `DateTimeDigitized` → `DateTime`. Kein EXIF-Datum ⇒ `taken_at`/`taken_year`
= `NULL` (unbekannt); das Änderungsdatum wird bewusst nie als Aufnahmedatum verwendet. Ungültige Werte
(`0000:00:00`, Zukunft, < 1826) werden verworfen.

## Speicherort (`storage.py`)

Layout: `visual_atlas.db`, `thumbnails/`, `previews/`, `models/`, `logs/`. Thumbnails sind inhaltsadressiert
(SHA-256) und teilen sich bei Duplikaten eine Datei. Prüfung: Existenz, Schreibtest, freier Platz
(Mindestreserve konfigurierbar). **Migration:** konsistente DB-Kopie über SQLite-Backup-API, Kopie der Thumbnails,
Verifikation (Integritätsprüfung, Zeilenzahlen), DB wird zuletzt „scharf“ umbenannt; Alt-Daten bleiben
unangetastet, bei Fehler wird nur Neu-Angelegtes entfernt und die App läuft am alten Ort weiter. **Verknüpfen**
übernimmt vorhandene Daten (Schema-Versionsprüfung). Die App-Konfiguration liegt separat im Benutzerprofil.

## Semantische Clusterkarte

`Repository.load_matrix` liefert die verfügbaren, L2-normalisierten Bildvektoren eines Modells. `clustering.py`
berechnet blockweise die Kosinus-Nachbarschaften und führt deterministisches DBSCAN aus (Ähnlichkeit ≥ 0,72;
mindestens drei Bilder inklusive des Bildes selbst, bei höchstens vier Bildern zwei). Zur Begrenzung des
Graphspeichers werden bei mehr als 64 Schwellen-Nachbarn pro Bild die 64 ähnlichsten Kanten behalten. Kleine
Gruppen erhalten damit einen definierten Fallback. Da Dichte-Nachbarschaften transitiv verbinden,
werden große Blätter ab 16 Bildern nur bei nachweisbar heterogenen Vektorgruppen vorsichtig aufgeteilt:
Ein niedriger 10%-Quantilwert der Paarähnlichkeiten und zwei ausreichend große, kompakte Teilgruppen
mit klarer gegenseitiger Trennung sind nötig. Bei langen Ketten sind Zwischenteilungen nur bei besonders
starker Trennung und deutlich besserer mittlerer innerer Ähnlichkeit zulässig. Die Entscheidung verwendet höchstens 64 repräsentative
Punkte pro Prüfung und maximal fünf Teilungsebenen. Homogene Cluster bleiben unabhängig von ihrer
Größe unverändert; die Themenhierarchie kann verwandte Blätter weiterhin zusammenfassen. Die
Blatt-ID des bisherigen kleinsten Bildes bleibt erhalten. Bei Personengewichtung gilt die bereits
verwendete Mischung aus Motivähnlichkeit und bestätigten Personenpaaren; unbekannte Personen
werden nicht als negatives Signal gewertet.

Anschließend werden ursprüngliche Ausreißer einmalig anhand der eingefrorenen Kernmitglieder
zugeordnet. Die adaptive Zuordnung kalibriert die Mindestähnlichkeit aus den Referenzen jedes
verfeinerten Blatts; bei neu geteilten Blättern benötigt sie zusätzlich breite Referenzähnlichkeit.
Bei mehreren Clustern muss der beste Treffer den zweitbesten um mindestens 0,03 übertreffen.
Die manuelle Mindestähnlichkeit und „Nur DBSCAN“ bleiben verfügbar. Ohne Kerncluster findet keine
Zuordnung statt.
Innerhalb einer Gruppe werden die ersten beiden PCA-Achsen mit deterministischem Vorzeichen genutzt und die Punkte auf eine
kompakte Kreisregion skaliert. Die Kerncluster-Prototypen (normalisierte Mittelvektoren) werden bis zu 512 Inseln
per klassischem MDS, darüber per PCA in 2D projiziert; Inselkreise werden anschließend deterministisch und ohne
Überlappung gepackt.

`cluster_layouts` speichert Fingerprint, Modellzusammenfassung und Berechnungszeit; `cluster_points` speichert
pro Modell und Bild Cluster-ID, Koordinate und Kern-/Nachzuordnungsstatus. Der Fingerprint umfasst
Layout-Algorithmusversion, Modellschlüssel/-version, Bild-IDs, Vektorinhalt und Zuordnungsparameter. Neue,
geänderte oder entfernte Embeddings sowie eine geänderte Schwelle invalidieren
damit den Cache, ohne die bestehende inkrementelle Synchronisation zu verändern. Unveränderte Gruppen behalten
ihre gespeicherten Zentren möglichst bei. Jahresfilter fragen nur die persistierte Karte ab und berechnen
keine neue Projektion. Die API liefert höchstens 100 Inseln je Seite, lokale Punktstichproben und wenige
repräsentative Thumbnails; Fotos einer gewählten Insel werden separat paginiert.

Diese kompakte, reine NumPy-Heuristik benötigt keine HDBSCAN/UMAP-Installation und ist reproduzierbar. Ihre
Grenzen: die Nachbarschaftssuche ist quadratisch in der Bildanzahl und kann auf sehr großen Sammlungen beim
ersten Layout Zeit beanspruchen. Ein einzelner Dichte-Schwellwert und die begrenzte Nachbarzahl können
unterschiedlich dichte oder stark überlappende Themen zusammenfassen/teilen; PCA erhält nicht alle
hochdimensionalen Nachbarschaften. Das Layout ist keine automatisch vergebene Bildtaxonomie. Ausschließlich
semantische lokale CLIP/SigLIP-Vektoren werden verwendet; `builtin-color` wird explizit als nicht semantischer
Fallback behandelt.

Über den Leaf-Clustern erzeugt die Fotoatlas-Übersicht eine abgeleitete, nicht persistierte Themenebene.
Nur aktuelle automatische Labels, die nach Unicode-NFKC, `casefold` und Whitespace-Normalisierung exakt
einem bekannten Kandidaten, einem dokumentierten kombinierten Namen oder einer gepflegten Motive-Familie entsprechen, liefern Label-Evidenz.
Die lokale Zero-Shot-Benennung prüft zunächst einzelne Motive, bei Konkurrenz verwandter Kandidaten
zusätzlich die stärkste Motive-Familie pro Bild. Ein breiter Familienname braucht weiterhin mindestens
0,20 mittlere Ähnlichkeit, mindestens 70% eindeutig unterstützende Bilder und mindestens 0,025 Abstand
zur zweitstärksten Familie; die Schwellen sind nicht kalibrierte Wahrscheinlichkeiten. Bei fehlender
Textevidenz oder uneindeutigen Motiven bleiben neutrale Namen samt Status erhalten. Ein neuer
Benennungsstand aktualisiert die Labels aus den vorhandenen lokalen Embeddings ohne erneute Blatt-
Clusterung oder Änderung der gespeicherten Geometrie.
Gleiche aktuelle beschreibende Labels werden zunächst unabhängig von der Kosinusähnlichkeit
der Kernzentren zu einer Themeninsel zusammengefasst. Normalisiert werden Unicode, Leerzeichen und
Groß-/Kleinschreibung. Neutrale Platzhalter wie „Cluster 1“, „Verschiedene Motive“ oder „Ähnliche Motive“
lösen keine Namensgruppierung aus. Gleichlautende aktuelle beschreibende Vorschläge („Möglich: …“)
bilden ausschließlich eine eigene, weiterhin als möglich gekennzeichnete Themeninsel; sie werden
nicht mit automatisch benannten oder neutralen Gruppen vermischt.

Andere Labels derselben gepflegten Kandidatenfamilie benötigen mindestens 0,68 Kosinusähnlichkeit
der normalisierten Mittelwerte der Kernbild-Embeddings. Die zwei expliziten Paare aus
`semantic_labels.py` benötigen mindestens 0,65. Familien-Tags allein reichen nicht aus; aktuelle
Labels unterschiedlicher Familien dürfen nicht zusammengeführt werden. Bei fehlenden, unbekannten,
generischen oder veralteten Labels ist weiterhin ein vorsichtiger rein semantischer Fallback ab 0,70
möglich; Gruppen mit solchen Blättern heißen neutral „Ähnliche Motive“. Außer bei exakten aktuellen
Namen bleiben ungültige Kernzentren Einzelthemen. Jede Verbindung unterschiedlich benannter
Gruppen muss die jeweilige Schwelle für **alle** Blattpaare erfüllen (Complete Linkage).
So kann eine Namensgruppe keine inkompatiblen Namen transitiv verbinden.
Die Zuordnung, Ordnung und Themen-ID sind deterministisch. Unterfilter ändern nur angezeigte Kinder und
Bildzahlen, nicht die zugrunde liegende Gruppierung. Leaf-IDs, Leaf-Mitgliedschaften, Ausreißer und
Einzelbildnavigation bleiben unverändert; ein Metacluster speichert weder Embeddings noch Bildpfade.
Die Übersicht bietet den Drill-down Themeninsel → bestehender Cluster → bestehende Bildansicht und bleibt
auch für einzelne oder nicht zuverlässig benannte Cluster verfügbar. Grenzwerte und Taxonomie sind
konservative Heuristiken, keine kalibrierten Wahrscheinlichkeiten; synthetische Tests belegen keine
Qualität auf echten Fotos.

## Mehrere Geräte und optionaler NAS-Cache

Jedes Gerät behält SQLite, Gesichter, Namen, Clusterlayouts, private Bildquellen und private Einstellungen
lokal. Bestehende Quellen werden beim Datenbankschema-Upgrade standardmäßig als `local` migriert. Eine NAS-
Quelle muss ausdrücklich als `shared`/`nas` angelegt werden. NAS-Originale werden ausschließlich gelesen.

Der gemeinsame Cache ist optional und standardmäßig schreibgeschützt. Ein einzelnes Gerät kann ihn explizit
als Writer setzen. Das dateibasierte Format heißt `fotoatlas.shared-cache`, Version 1. `manifest.json`
enthält stabile Quell-ID, normalisierten relativen Pfad, Datei-SHA-256, Modell-ID/-Hash, Modellversion,
Preprocessing-ID und Dimensionszahl. Embeddings liegen als inhaltsadressierte Float32-Objekte unter
`objects/`; Vorschaubilder werden derzeit nicht geteilt. Nur kompatible Einträge werden übernommen.
Bei fehlendem oder beschädigtem Cache wird lokal gerechnet; Originaldateien bleiben unverändert.
Gesichtsvektoren, Personennamen, Clusterlayouts und absolute Gerätepfade werden nicht geschrieben.
Die relativen Namen gemeinsamer Bilder sind für Leser des Caches sichtbar. Die enthaltenen Hashes
belegen keine Authentizität: Der Cache muss durch NAS-Zugriffsrechte vor fremden Schreibern geschützt sein.

Ein Manifest-Eintrag hat beispielsweise die folgende Struktur (die angegebenen Hash-Platzhalter
stehen für jeweils 64 kleingeschriebene Hexzeichen):

```json
{
  "source_id": "familienarchiv",
  "relative_path": "2024/ausflug.jpg",
  "file_sha256": "<SHA-256 der Originaldatei>",
  "model_id": "builtin-color",
  "model_hash": "<SHA-256 der Modellidentität>",
  "model_version": "1",
  "preprocessing": "<SHA-256 der Vorverarbeitung>",
  "dimensions": 192,
  "object": "<SHA-256 des Vektorobjekts>",
  "object_sha256": "<derselbe SHA-256 des Vektorobjekts>"
}
```

Der Eintragsschlüssel ist SHA-256 eines kompakten ASCII-JSON-Arrays aus `source_id`,
`relative_path`, `file_sha256`, `model_id`, `model_hash`, `preprocessing`, `model_version`
und `dimensions` in dieser Reihenfolge (`ensure_ascii=true`, ohne Leerzeichen). Das Objekt liegt
unter `objects/<erste zwei Hashzeichen>/<object>.f32` und besteht aus `dimensions` IEEE-754-Float32
in Little-Endian-Reihenfolge. Leser prüfen sämtliche Felder, Hashes, Dateigröße und endliche,
normalisierte Vektoren; ein nicht passender Eintrag ist ein Cache-Miss. Schreibberechtigte Geräte
müssen exklusiv koordiniert werden. Eine verwaiste Schreibsperre nach einem Absturz wird nicht
automatisch aufgehoben; vor dem manuellen Entfernen muss sichergestellt sein, dass kein Writer läuft.
Defekte oder verwaiste Daten sind kein Anlass, Originale zu löschen. Fehlen die benötigten sicheren
Dateisystemoperationen, wird der Cache nicht verwendet und lokal gerechnet.

## Sicherheit

Der CLI-Standard bindet an `127.0.0.1`; Host-/Origin-Prüfungen schützen zusätzlich gegen DNS-Rebinding/CSRF.
Optionaler LAN-Betrieb ist nur über explizite CLI-Option `--lan`, TLS-Zertifikat und Allowlist möglich. Der Hash
des nur lokal festgelegten Passworts wird mit scrypt gespeichert; erfolgreiche Anmeldung setzt eine zeitlich
begrenzte `Secure`, `HttpOnly`, `SameSite=Strict`-Sitzung. Login-Versuche und Origins werden geprüft. Bilder
bleiben ID-basiert; Pfad-, Quellen-, Modell-, Speicherort- und Embedding-Löschoperationen bleiben localhost-only.
Für Gerätezertifikat und Firewall siehe README.
