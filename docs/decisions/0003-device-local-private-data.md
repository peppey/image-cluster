# ADR 0003: Geräteeigene und gemeinsame Bestände trennen

- **Status:** Beschlossen; im aktuellen Desktop-Verhalten implementiert.

## Kontext

Eine Installation kann sowohl geräteeigene Ordner als auch einen gemeinsam
genutzten NAS-Bestand erfassen. Die Datenbank unterscheidet lokale und
gemeinsame Quellen; bestehende Quellen werden beim Upgrade als lokal behandelt.

## Entscheidung

Jedes Gerät behält seine SQLite-Datenbank, privaten Quellen, Einstellungen,
Gesichtsdaten, Personennamen und Clusterlayouts lokal. Ein Bestand wird nur
dann geräteübergreifend als Quelle behandelt, wenn er ausdrücklich als
`shared`/`nas` registriert wurde. Der optionale gemeinsame Cache verarbeitet
ausschließlich Einträge solcher Quellen; er synchronisiert keine Datenbanken,
Personen oder Clusterlayouts.

## Alternativen

- **Eine gemeinsame Datenbank oder automatische Synchronisierung aller
  Geräteprofile:** nicht implementiert und nicht als Architekturentscheidung
  dokumentiert.
- **Private Ordner automatisch als gemeinsame Quellen behandeln:** widerspricht
  der expliziten Quelltyp-Auswahl und der Migration bestehender Quellen als
  `local`. **Offene Frage:** Ob es dazu eine weitere historische Abwägung gab,
  ist nicht dokumentiert.

## Konsequenzen

- Lokale Daten und Analyseergebnisse werden nicht allein durch das Erfassen
  derselben Bilder auf anderen Geräten verfügbar.
- Für gemeinsame Originale muss jedes Gerät die gemeinsame Quelle mit stabiler
  Kennung eintragen.
- Der Cache kann Embeddings gemeinsamer Bilder enthalten; relative Bildpfade
  sind für Cache-Leser sichtbar. Er enthält keine Gesichtsdaten, Namen,
  Clusterlayouts oder absoluten Gerätepfade.

## Belege

- [Architektur: gerätelokale Daten und Cache-Inhalt](../ARCHITECTURE.md#L99-L113)
- [README: mehrere Geräte und NAS](../../README.md#L158-L175)
- [Bestehende Quellen werden als `local` migriert](../../src/visual_atlas/db.py#L135-L153)
- [Explizite lokale/geteilte Quelltypen](../../src/visual_atlas/db.py#L215-L231)
- [Private Quellen werden nicht in den gemeinsamen Cache publiziert](../../src/visual_atlas/embeddings/pipeline.py#L84-L91)

## Abgrenzung

[PR #23](https://github.com/peppey/image-cluster/pull/23) beschreibt eine
Android-App mit App-eigener SQLite-Datenbank. Sie ist am 2026-12-27 offen,
Draft und nicht gemergt; diese ADR beschreibt daher nicht deren
Implementierungsstatus.
