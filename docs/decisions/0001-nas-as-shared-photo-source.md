# ADR 0001: NAS als gemeinsame Bildquelle

- **Status:** Beschlossen; im aktuellen Desktop-Verhalten implementiert.

## Kontext

Mehrere Geräte sollen dieselben Originalbilder betrachten können, ohne ihre
lokalen Anwendungsdaten zusammenzulegen. Die Anwendung erwartet Bildquellen als
lesbare Ordner.

## Entscheidung

Ein NAS-Ordner wird auf jedem Gerät ausdrücklich als gemeinsame (`shared`/
`nas`) Quelle mit stabiler Kennung registriert. Die Originale werden nur
gelesen. Der optionale gemeinsame Cache ist davon getrennt: Er ist standardmäßig
nur lesbar und enthält wiederverwendbare Embeddings, keine Originale oder
Vorschaubilder.

## Alternativen

- **Die Anwendung verändert Originale auf dem NAS:** nicht Teil der
  beschlossenen Schnittstelle; die dokumentierte Regel ist ausschließliches
  Lesen. **Offene Frage:** Ob es dazu eine weitere historische Abwägung gab, ist
  nicht dokumentiert.
- **NAS als gemeinsamer Anwendungsdatenbank-Speicher:** nicht implementiert;
  jede Installation behält ihre eigene Datenbank.

## Konsequenzen

- Der NAS-Pfad muss auf jedem Gerät als lesbarer Ordner verfügbar sein; dieselbe
  Quelle muss mit derselben stabilen Kennung registriert werden.
- Der Cache kann bei Fehlen oder Fehlern ausgelassen werden; Embeddings werden
  dann lokal berechnet. Cache-Zugriff ersetzt weder Datenbank noch Backup.
- Für das Schreiben in den Cache muss ein Gerät ausdrücklich als Writer
  konfiguriert werden; die Originalquelle bleibt davon unberührt.

## Belege

- [Architektur: Quellen und Cache](../ARCHITECTURE.md#L99-L113)
- [README: mehrere Geräte und NAS](../../README.md#L158-L175)
- [Quelltypen und Kennungen](../../src/visual_atlas/db.py#L215-L231)
- [Lesbarer Ordner und Quelltyp](../../src/visual_atlas/app.py#L292-L317)
- [Cache-Nutzung nur für gemeinsame Quellen](../../src/visual_atlas/embeddings/pipeline.py#L84-L110)

## Abgrenzung

Die Android-Funktion aus [PR #23](https://github.com/peppey/image-cluster/pull/23)
ist am 2026-12-27 als Draft nicht gemergt. Sie ist kein Bestandteil dieser
Desktop-Entscheidung.
