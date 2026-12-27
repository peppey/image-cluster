# Synthetische Desktop-Demo

Nach der normalen Installation (`pip install -e .`) starten Sie aus dem Repository:

```bash
python scripts/demo.py
```

Die Demo öffnet die bestehende Fotoatlas-Oberfläche mit 18 lokal gezeichneten,
abstrakten Motiven (Wald, Meer und Stadt). Die Bildsuche funktioniert mit den
englischen Stichwörtern `forest`, `ocean` und `city`. Cluster und Suchtreffer
verwenden deterministische synthetische Fixture-Vektoren; sie sind ein
Funktionsbeispiel und belegen keine echte ML-Qualität.

Konfiguration, Datenbank, Vorschaubilder und generierte Bilder liegen gemeinsam
in einem neuen temporären Ordner. Er wird beim Beenden gelöscht. Der Server
bindet fest an `127.0.0.1`, verwendet weder NAS noch Secrets und lädt keine
Modelle oder anderen externen Daten. Quellen-, Speicher-, Modell- und
Dateiauswahl-Aktionen sind in der Demo gesperrt. Ein anderer Port ist mit
`--port 8766` möglich; `--no-browser` unterdrückt das Öffnen eines Browserfensters.
