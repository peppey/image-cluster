# Architektur und Entscheidungen

## Überblick

```
static UI (HTML/JS)  ──HTTP/JSON (127.0.0.1)──►  api.py (FastAPI)
                                                    │
                                              app.py (AppContext: Config, Speicherortwechsel, Quellen)
                    ┌───────────────┬───────────────┼────────────────┬───────────────┐
                 sync.py        scanner.py      imaging.py     embeddings/       storage.py
          (Import, Diff, Jobs)  (Dateibaum)   (Hash, EXIF)   (Modelle, Pipeline) (Prüfung, Migration)
                    └───────────────┴──────► db.py (SQLite, Repository) ◄──── thumbnails.py
```

Schichten sind über schmale Schnittstellen getrennt: UI kennt nur die API; `sync` kennt `Repository`,
`ThumbnailStore` und eine `ImageEmbedder`-Factory; Modelle kennen weder DB noch Dateisystem-Layout.

## Entscheidungen

| Thema | Entscheidung | Begründung |
|---|---|---|
| Plattform | Python-Backend + lokale Web-UI (kein Electron) | Bester Zugang zu ML-Ökosystem (torch/open_clip), kein Build-Schritt, UI-Bibliothek nicht nötig; Ordnerdialog via tkinter-Subprozess. |
| Datenbank | SQLite (WAL), thread-lokale Verbindungen | Null-Admin, transaktional, robust bei Abbruch, ausreichend für 10⁵–10⁶ Bilder. |
| Embedding-Speicher | `embeddings`-Tabelle, PK `(image_id, model_id)`, float32-BLOB, L2-normalisiert | Eindeutige Verknüpfung Bild↔Embedding↔Modell, atomar mit Metadaten, mehrere Modelle parallel, FK-Cascade. Für größere Mengen lädt `Repository.load_matrix` eine NumPy-Matrix; ein ANN-Index (FAISS/hnswlib) kann später daraus aufgebaut und im Datenordner abgelegt werden. |
| Modell | Standard: OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`, 512 Dim.); SigLIP wählbar | Gemeinsamer Bild-/Textraum → Freitextsuche und Ähnlichkeitssuche mit demselben Modell; B/32 ist auf CPU brauchbar schnell. Optionale Abhängigkeit, damit die Basisinstallation klein bleibt. Fallback `builtin-color` (nicht semantisch) hält App und Tests ohne torch lauffähig. |
| Modellwechsel | `models`-Tabelle (id, Name, Version); Embeddings pro Modell | Wechsel erzeugt nur fehlende Embeddings des neuen Modells; alte bleiben; gezieltes Löschen/Neu-Erstellen über API/UI. |
| Sprache der UI | Deutsch | Entspricht der Aufgabenstellung. |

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

## Sicherheit

Bindung an `127.0.0.1`; Host-/Origin-Prüfung gegen DNS-Rebinding/CSRF. Bild-Endpunkte arbeiten nur mit Bild-IDs,
nie mit Client-Pfaden. Originale werden nur mit `open(..., 'rb')`/Pillow gelesen.

## Vorbereitete Erweiterungen

* **Semantische Suche:** `ImageEmbedder.embed_texts` (CLIP-Backend implementiert) + `Repository.load_matrix` →
  Kosinus-Ähnlichkeit (Skalarprodukt, da normalisiert). „Ähnliche Bilder“ = Zeilenvektor gegen Matrix.
* **Clustering/2D:** neues Modul `visualization/` (UMAP/PCA → 2D, Clustering) auf `load_matrix`; Ergebnisse als
  weitere Tabelle (z. B. `projections(model_id, image_id, x, y, cluster)`) cachen.
* **Jahresfilter:** `taken_year` ist indiziert; `query_images` und `load_matrix` unterstützen `year_from/year_to`
  und `unknown_year` bereits; `/api/years` liefert das Histogramm für den Slider. „Unbekannt“ ist eine eigene Kategorie.
* **Schema-Migrationen:** `meta.schema_version`.
