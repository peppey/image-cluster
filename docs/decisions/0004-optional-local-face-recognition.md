# ADR 0004: Optionale lokale Gesichtserkennung

- **Status:** Beschlossen; optionale Funktion im aktuellen Desktop-Verhalten.

## Kontext

Gesichtserkennung benötigt zusätzliche Laufzeitabhängigkeiten und YuNet-/SFace-
Modelle. Gesichtsdaten und Personennamen sind sensible, gerätebezogene Daten.

## Entscheidung

Gesichtserkennung ist standardmäßig ausgeschaltet und wird nur nach
ausdrücklicher Aktivierung mit lokal verfügbaren Modellen verwendet. Die
OpenCV-Abhängigkeit ist ein optionales Installations-Extra. Modelle werden nicht
gebündelt; ein manueller lokaler Import ist möglich. Ein Modell-Download ist
separat und ausdrücklich zu bestätigen. Gesichtsdaten und Namen bleiben lokal.

## Alternativen

- **Gesichtserkennung stets aktivieren oder als Basisabhängigkeit erzwingen:**
  nicht die beschlossene Konfiguration; eine historische Vergleichsbegründung
  ist nicht dokumentiert. **Offene Frage:** Ob es dazu weitere historische
  Erwägungen gab, ist nicht dokumentiert.
- **Gesichter an einen entfernten Erkennungsdienst senden:** nicht Teil der
  Implementierung; die Gesichtsfunktion ist lokal ausgeführt.

## Konsequenzen

- Nutzer müssen die optionale Abhängigkeit installieren und lokale Modelle
  bereitstellen, bevor sie die Funktion aktivieren können.
- Modell-Download ist kein stiller Nebeneffekt der Aktivierung; lokale Importe
  bleiben möglich.
- Der lokale Status ist keine Garantie für Genauigkeit oder Fehlerfreiheit;
  die README weist darauf hin, dass Erkennungsqualität nicht mit echten Fotos
  getestet wurde.

## Belege

- [Standardmäßig deaktivierte Gesichtsoption und Modellpfade](../../src/visual_atlas/config.py#L20-L35)
- [Optionales OpenCV-Extra](../../pyproject.toml#L17-L22)
- [Lokales Opt-in und Modellprüfung](../../src/visual_atlas/app.py#L92-L110)
- [Face-Modul: lokal, ohne Sync oder Gesichtsdaten-HTTP](../../src/visual_atlas/faces.py#L1-L5)
- [README: Optionale Personen und Modelle](../../README.md#L84-L107)
- [Architektur: lokale Gesichter und Namen](../ARCHITECTURE.md#L99-L111)

## Abgrenzung

Die am 2026-12-27 offene, nicht gemergte [Android-PR #23](https://github.com/peppey/image-cluster/pull/23)
führt laut Beschreibung keine Gesichtsmerkmale ein. Die optionale Desktop-
Funktion darf daher nicht als Android-Funktion verstanden werden.
