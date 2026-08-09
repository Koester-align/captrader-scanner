# CapTrader AI Market Scanner

Scanner für **Cash-Secured Puts** und **Covered Calls** – zwei Teile, ein Rechenkern:

| Datei | Was es ist | Daten |
|---|---|---|
| `app.py` | Vollwertige **Streamlit-App**: Profi-Scanner (Multi-Expiry, Delta-Ziel, Liquiditäts- & Vola-Filter), **Risiko-Briefing je Setup**, Markt-Regime-Automatik, editierbares Depot (`depot.json`), Trade-Journal (`trade_journal.csv`), Einzelwert-Cockpit | Live via Yahoo Finance **oder** eingebauter Demo-Modus |
| `index.html` | **Web-Demo** ohne Backend: gleiche Formeln (Black-Scholes, RSI, Pivots, Expected Move) als responsive Single-File-App für Handy & Desktop | Synthetisch (deterministisch) |

> Alle Kennzahlen sind Modellwerte – keine Anlageberatung.

## Risiko-Briefing

Jede Treffer-Karte im Scanner hat einen Button **🔎 Risiko-Check**. Der prüft das
konkrete Setup – diesen Strike, diesen Verfall – auf Dinge, die die Kennzahlen
nicht zeigen, und fasst sie zu einer Ampel zusammen:

| Check | Frage |
|---|---|
| Termine: Earnings | Fallen Quartalszahlen in die Laufzeit? Wie weit vor Verfall? |
| Event-Prämie in der Vola | Liegt die ATM-Vola deines Verfalls über den Nachbar-Verfällen? Dann preist der Markt dort ein Ereignis ein. |
| Puffer im Praxistest | Wie oft wäre dieser Puffer in überlappenden Zeitfenstern der letzten 2 Jahre tatsächlich gerissen – verglichen mit dem, was Black-Scholes veranschlagt? |
| Gap-Risiko | Größter Tagesverlust der letzten 12 Monate gegen den Puffer. |
| Termine: Ex-Dividende | Mechanischer Kursabschlag innerhalb der Laufzeit. |
| Kursziel vs. Strike | Liegt das Analysten-Kursziel unter dem Strike? |
| Short Interest | Anteil leerverkaufter Aktien am Free Float. |
| News-Stimmung | Signalwort-Auszählung der Schlagzeilen, plus die Schlagzeilen zum Selbstlesen. |

Zwei ehrliche Einschränkungen, die auch in der App stehen: Die Stimmungsbewertung
**zählt Signalwörter** und versteht keinen Inhalt – weder Ironie noch Verneinung
noch Kontext. Und die Puffer-Statistik nutzt überlappende Zeitfenster, die
Einzelwerte sind also nicht unabhängig voneinander.

## Lokal starten

```bash
pip install -r requirements.txt
streamlit run app.py
```

In der Sidebar **Demo-Modus** aktivieren → sofort ohne Internet testbar. Die Web-Demo (`index.html`) einfach im Browser öffnen.

## Live deployen

**1. Streamlit Community Cloud** – empfohlen für die echte App (kostenlos):
[share.streamlit.io](https://share.streamlit.io) → mit GitHub anmelden → *New app* → dieses Repo, Branch `main`, Main file `app.py` → *Deploy*.
Hinweise: Yahoo drosselt Cloud-IPs gelegentlich (dann Demo-Modus nutzen oder kurz warten). `depot.json` und `trade_journal.csv` sind dort **nicht dauerhaft** – der Container wird bei Neustarts zurückgesetzt.

**2. GitHub Pages** – für die Web-Demo (kostenlos):
Repo → *Settings* → *Pages* → Source: *Deploy from a branch*, Branch `main`, Ordner `/ (root)` → Speichern.
Nach ~1 Minute liegt die Demo unter `https://<benutzername>.github.io/captrader-scanner/`.

**Alternative:** Hugging Face Spaces (Template „Streamlit") funktioniert ebenfalls gut für `app.py`.

## Repo auf GitHub bringen

Am Rechner:

```bash
git init -b main
git add .
git commit -m "CapTrader Scanner v2"
git remote add origin https://github.com/<benutzername>/captrader-scanner.git
git push -u origin main
```

Nur am Handy: auf github.com ein neues Repo `captrader-scanner` anlegen → *uploading an existing file* → alle Dateien aus dem ZIP hochladen → committen. Danach Schritt 1 und/oder 2 oben.
