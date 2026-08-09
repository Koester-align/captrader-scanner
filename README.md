# CapTrader AI Market Scanner

Scanner für **Cash-Secured Puts** und **Covered Calls** – zwei Teile, ein Rechenkern:

| Datei | Was es ist | Daten |
|---|---|---|
| `app.py` | Vollwertige **Streamlit-App**: Profi-Scanner (Multi-Expiry, Delta-Ziel, Liquiditäts- & Vola-Filter), Markt-Regime-Automatik, editierbares Depot (`depot.json`), Trade-Journal (`trade_journal.csv`), Einzelwert-Cockpit | Live via Yahoo Finance **oder** eingebauter Demo-Modus |
| `index.html` | **Web-Demo** ohne Backend: gleiche Formeln (Black-Scholes, RSI, Pivots, Expected Move) als responsive Single-File-App für Handy & Desktop | Synthetisch (deterministisch) |

> Alle Kennzahlen sind Modellwerte – keine Anlageberatung.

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
