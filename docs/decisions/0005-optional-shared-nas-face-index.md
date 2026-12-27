# ADR 0005: Optionaler gemeinsamer Gesichtsindex für NAS-Bilder

- **Status:** Beschlossene Zielarchitektur, noch nicht implementiert (27.12.2026).

## Kontext

Mehrere Geräte nutzen dieselben NAS-Fotos. Personen sollen nicht auf jedem Gerät erneut benannt werden müssen. Die derzeitige lokale Gesichtserkennung und Datentrennung sind in [ADR 0003](0003-device-local-private-data.md) und [ADR 0004](0004-optional-local-face-recognition.md) dokumentiert.

## Entscheidung

Für ausdrücklich als gemeinsam registrierte NAS-Quellen soll optional ein geschützter, dateibasierter Gesichtsindex verfügbar sein. Die Erkennung und Zuordnung werden lokal auf den Geräten berechnet; das NAS bleibt Speicher, kein Anwendungsserver. Der gemeinsame Index darf ausschließlich Merkmale und Personenzuordnungen von ausdrücklich freigegebenen NAS-Bildern enthalten. Gesichtsdaten, Namen und Zuordnungen privater lokaler Bilder bleiben gerätelokal und dürfen niemals in den gemeinsamen Index gelangen.

Die Funktion ist standardmäßig deaktiviert. Zugriff und Schreibberechtigung sind ausdrücklich zu konfigurieren; keine gemeinsame beschreibbare SQLite-Datenbank. Modellversion, Quellkennung und Bildidentität müssen bei der Wiederverwendung geprüft werden. Der Index muss gegen unbefugten Zugriff geschützt sowie bei Widerruf, Korrektur oder Löschung aktualisierbar sein. Kein Cloud-Dienst und keine Internetübertragung von Gesichtsdaten.

## Alternativen

- **Nur gerätelokale Gesichtsdaten:** heutiger Stand, bleibt Standard und Fallback.
- **Zentraler Erkennungsserver:** passt nicht zum NAS-als-Speicher-Konzept (ADR 0001).
- **Alle Gesichter synchronisieren:** verletzt die Trennung lokaler und gemeinsamer Bildquellen.

## Konsequenzen und offene Fragen

- Gemeinsame Personenbezeichnungen können zwischen berechtigten Geräten wiederverwendet werden.
- Ein explizit konfigurierter Writer und versionierte, atomare Index-Updates sind bevorzugt; Leser müssen bei Fehlern auf lokale Verarbeitung zurückfallen.
- Vor der Implementierung sind insbesondere Schutz der biometrischen Merkmale, Zugriff, Einwilligung, Widerruf/Löschung, Konflikte bei Namenskorrekturen und die Gerätekompatibilität konkret zu klären und mit synthetischen Testfällen zu prüfen.
- ADR 0003 und ADR 0004 beschreiben weiterhin den implementierten Ist-Stand. Diese Entscheidung ergänzt sie ausschließlich um die optionale, zukünftige Ausnahme für den freigegebenen NAS-Bestand; sie ist weder eine Implementierung noch eine Freigabe zur Übertragung realer Gesichtsdaten.
