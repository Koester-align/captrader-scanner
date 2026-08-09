# =====================================================================
#  CapTrader AI Market Scanner  ·  Version 2.0
# ---------------------------------------------------------------------
#  Cash-Secured-Put- & Covered-Call-Scanner mit:
#   · Markt-Dashboard + Regime-Logik (VIX/Nasdaq steuern die Filter)
#   · Profi-Scanner (Multi-Expiry, Delta-Ziel, Liquiditäts- & VRP-Filter)
#   · Depot-Manager (persistent in depot.json, editierbar)
#   · Trading-Cockpit (Einzelwert, Option-Chain, Expected Move, Ex-Div)
#   · Trade-Journal (trade_journal.csv, Trefferquoten-Auswertung)
#   · Offline-Demo-Modus: komplette App ohne Internet/Yahoo testbar
#
#  Start:  streamlit run app.py
# =====================================================================

import hashlib
import json
import re
import time
import concurrent.futures
from datetime import datetime, timedelta, date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy.stats import norm

# --- HTTP-Session (curl_cffi umgeht Yahoo-Rate-Limits; sauberer Fallback) ---
try:
    from curl_cffi import requests as crequests
    SESSION = crequests.Session(impersonate="chrome")
except Exception:
    crequests = None
    SESSION = None


def http_get(url, timeout=8, **kw):
    """GET mit curl_cffi wenn verfügbar, sonst Standard-requests."""
    if crequests is not None:
        return crequests.get(url, impersonate="chrome", timeout=timeout, **kw)
    import requests as _rq
    return _rq.get(url, timeout=timeout, **kw)


def make_ticker(symbol):
    """yf.Ticker mit Session; fällt zurück, falls die yfinance-Version
    das session-Argument nicht (mehr) akzeptiert."""
    if SESSION is not None:
        try:
            return yf.Ticker(symbol, session=SESSION)
        except TypeError:
            pass
    return yf.Ticker(symbol)


# --- SETUP ---
st.set_page_config(page_title="CapTrader AI Market Scanner", layout="wide")

APP_DIR = Path(__file__).resolve().parent
DEPOT_FILE = APP_DIR / "depot.json"
JOURNAL_FILE = APP_DIR / "trade_journal.csv"

# =====================================================================
# === MATH START ===  (reiner Rechen-Kern, ohne Streamlit/Netzwerk)
# =====================================================================

RISK_FREE = 0.04


def calculate_rsi(close, window=14):
    """RSI nach Wilder (EWM-Glättung). Gibt Serie mit gleichem Index zurück."""
    if close is None or len(close) < window + 1:
        idx = close.index if close is not None else None
        return pd.Series(50.0, index=idx)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
    return rsi.fillna(50.0)


def _bsm_d1(S, K, T, sigma, r=RISK_FREE):
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def calculate_bsm_delta(S, K, T, sigma, r=RISK_FREE, option_type="put"):
    """Black-Scholes-Delta. Put-Delta ist negativ."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = _bsm_d1(S, K, T, sigma, r)
    return float(norm.cdf(d1)) if option_type == "call" else float(norm.cdf(d1) - 1)


def bsm_price(S, K, T, sigma, r=RISK_FREE, option_type="put"):
    """Theoretischer Optionspreis (für Demo-Modus & Plausibilisierung)."""
    if S <= 0 or K <= 0:
        return 0.0
    if T <= 0 or sigma <= 0:
        return max(0.0, (K - S) if option_type == "put" else (S - K))
    d1 = _bsm_d1(S, K, T, sigma, r)
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "put":
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def realized_vol(close, days=30):
    """Annualisierte realisierte Volatilität der letzten `days` Handelstage."""
    if close is None or len(close) < days // 2:
        return None
    rets = np.log(close / close.shift(1)).dropna().tail(days)
    if len(rets) < 10:
        return None
    return float(rets.std() * np.sqrt(252))


def _completed_row(hist, freq="D"):
    """Letzte ABGESCHLOSSENE Kerze (heute laufender Tag / laufende Woche
    wird übersprungen). freq: 'D' oder 'W'."""
    if hist is None or len(hist) == 0:
        return None
    idx = hist.index[-1]
    ts = idx
    try:
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert(None)
    except Exception:
        pass
    try:
        incomplete = pd.Timestamp(ts).to_period(freq) == pd.Timestamp.now().to_period(freq)
    except Exception:
        incomplete = False
    if incomplete:
        return hist.iloc[-2] if len(hist) >= 2 else None
    return hist.iloc[-1]


def calculate_pivots(hist_daily, hist_weekly):
    """Klassische Pivot-Punkte aus der letzten abgeschlossenen Tages- und
    Wochenkerze. (Fix: vorher ungültiger yfinance-Zeitraum '3wk'.)"""
    row_d = _completed_row(hist_daily, "D")
    if row_d is None:
        return None
    h, l, c = float(row_d["High"]), float(row_d["Low"]), float(row_d["Close"])
    p = (h + l + c) / 3
    piv = {
        "P": p,
        "S1": 2 * p - h,
        "S2": p - (h - l),
        "R1": 2 * p - l,
        "R2": p + (h - l),
    }
    row_w = _completed_row(hist_weekly, "W")
    if row_w is not None:
        hw, lw, cw = float(row_w["High"]), float(row_w["Low"]), float(row_w["Close"])
        pw = (hw + lw + cw) / 3
        piv["W_S2"] = pw - (hw - lw)
        piv["W_R2"] = pw + (hw - lw)
    else:
        piv["W_S2"] = piv["S2"]
        piv["W_R2"] = piv["R2"]
    return piv


def atm_iv_from_chain(chain, price):
    """Implizite Vola des Strikes am nächsten am Kurs (für Expected Move)."""
    if chain is None or len(chain) == 0 or "impliedVolatility" not in chain:
        return None
    try:
        iv = chain.loc[(chain["strike"] - price).abs().idxmin(), "impliedVolatility"]
        iv = float(iv)
        if np.isfinite(iv) and 0.01 < iv < 4.0:
            return iv
    except Exception:
        pass
    return None


# === MATH END ===

# =====================================================================
# --- SENTIMENT & SCORING (Fix: Wortgrenzen statt Substring-Matching) ---
# =====================================================================

BULL_WORDS = {
    "beat", "beats", "growth", "profit", "profits", "upgrade", "upgraded",
    "surge", "surges", "record", "strong", "demand", "rally", "buy",
    "outperform", "raises", "raised", "bullish", "gain", "gains", "jump",
    "jumps", "soar", "soars", "optimism", "expands", "wins",
}
BEAR_WORDS = {
    "miss", "misses", "downgrade", "downgraded", "decline", "declines",
    "warning", "warns", "lawsuit", "risk", "risks", "fall", "falls",
    "drop", "drops", "plunge", "plunges", "selloff", "sell-off", "cut",
    "cuts", "bearish", "weak", "fear", "fears", "slump", "tumble",
    "tumbles", "probe", "recall",
}


def keyword_sentiment(texts):
    """Heuristisches News-Sentiment auf Basis ganzer Wörter.
    Bewusst als 'Heuristik' gelabelt - kein echtes NLP-Modell."""
    if not texts:
        return "Neutral", "🟡 News: keine aktuellen Daten", 0.5
    tokens = []
    for t in texts[:8]:
        tokens += re.findall(r"[a-zA-Z][a-zA-Z\-]+", str(t).lower())
    bull = sum(1 for w in tokens if w in BULL_WORDS)
    bear = sum(1 for w in tokens if w in BEAR_WORDS)
    score = min(0.9, max(0.1, 0.5 + 0.05 * (bull - bear)))
    if score > 0.58:
        status, icon = "Bullish", "🟢"
    elif score < 0.42:
        status, icon = "Bearish", "🔴"
    else:
        status, icon = "Neutral", "🟡"
    headline = str(texts[0])[:90]
    return status, f"{icon} News ({bull}▲/{bear}▼): {headline}", score


def get_analyst_conviction(info):
    """Sterne-Grundlage aus Kursziel-Upside & Umsatzwachstum."""
    try:
        current = info.get("currentPrice") or info.get("regularMarketPrice") or 0
        target = info.get("targetMedianPrice") or 0
        upside = ((target / current) - 1) * 100 if current and target else 0
        rev_growth = (info.get("revenueGrowth") or 0) * 100
        if rev_growth > 40:
            return f"🚀 HYPER-GROWTH (+{rev_growth:.0f}% Wachst.)", "#9b59b6"
        if upside > 15 and rev_growth > 5:
            return f"✅ Stark (Ziel: +{upside:.0f}%, Wachst.: {rev_growth:.1f}%)", "#27ae60"
        if upside > 25:
            return f"💎 Quality-Dip (Ziel: +{upside:.0f}%)", "#2980b9"
        if upside < 0 or rev_growth < -2:
            return f"⚠️ Warnung (Ziel: {upside:.1f}%, Wachst.: {rev_growth:.1f}%)", "#e67e22"
        return f"⚖️ Neutral (Ziel: +{upside:.0f}%)", "#7f8c8d"
    except Exception:
        return "🔍 Check nötig", "#7f8c8d"


def stars_from(analyst_txt, rsi, uptrend, vrp):
    s = 3.0 if "HYPER" in analyst_txt else 2.0 if "Stark" in analyst_txt \
        else 2.0 if "Quality" in analyst_txt else 1.0 if "Neutral" in analyst_txt else 0.0
    if rsi is not None and rsi < 35:
        s += 0.5
    if uptrend:
        s += 0.5
    if vrp is not None and vrp >= 1.2:
        s += 0.5
    return min(s, 4.0)


# =====================================================================
# --- DEMO-DATENQUELLE (Offline-Modus: App komplett ohne Yahoo testbar) ---
# =====================================================================

DEMO_SECTORS = ["Technology", "Healthcare", "Financials", "Energy",
                "Consumer", "Industrials", "Communication"]

DEMO_HEADLINES_BULL = [
    "Company beats earnings estimates, raises full-year guidance",
    "Analysts upgrade stock on strong demand and record margins",
    "Shares rally as growth accelerates in core segment",
]
DEMO_HEADLINES_BEAR = [
    "Company warns on weak demand, shares drop after downgrade",
    "Quarterly results miss estimates amid margin decline",
    "Stock falls as lawsuit risk weighs on outlook",
]


def _seed(symbol, salt=0):
    return int(hashlib.md5(f"{symbol}|{salt}".encode()).hexdigest()[:8], 16)


def _demo_base_iv(symbol):
    return 0.22 + (_seed(symbol, 9) % 55) / 100.0  # 0.22 .. 0.76


def demo_history(symbol, period="2y", interval="1d"):
    rng = np.random.default_rng(_seed(symbol, 1 if interval == "1d" else 2))
    if interval == "1wk":
        idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30, freq="W-FRI")
        vol = rng.uniform(0.03, 0.08)
    else:
        n_req = {"2y": 505, "1y": 252, "6mo": 128, "5d": 5}.get(period, 300)
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_req)
        vol = rng.uniform(0.014, 0.038)
    n = len(idx)  # kann je nach Wochenende von n_req abweichen
    base = 25 + (_seed(symbol, 3) % 420)
    rets = rng.normal(rng.normal(0.0006, 0.0004), vol, n)
    close = base * np.exp(np.cumsum(rets))
    spread = rng.uniform(0.004, 0.02, n)
    high = close * (1 + spread)
    low = close * (1 - spread)
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, n)
    volu = rng.integers(4e5, 3e7, n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volu},
        index=idx,
    )


def demo_last_price(symbol):
    return float(demo_history(symbol, "2y", "1d")["Close"].iloc[-1])


def demo_expiries(symbol):
    today = date.today()
    days_to_fri = (4 - today.weekday()) % 7
    first_fri = today + timedelta(days=days_to_fri)
    out = []
    for w in range(0, 11):
        d = first_fri + timedelta(weeks=w)
        if 5 <= (d - today).days <= 75:
            out.append(d.strftime("%Y-%m-%d"))
    return out


def demo_chain(symbol, expiry):
    price = demo_last_price(symbol)
    days = max(1, (datetime.strptime(expiry, "%Y-%m-%d").date() - date.today()).days)
    T = days / 365.0
    base_iv = _demo_base_iv(symbol)
    rng = np.random.default_rng(_seed(symbol, 4) + days)
    step = max(0.5, round(price * 0.025, 1))
    strikes = np.round(np.arange(price * 0.70, price * 1.16, step), 2)

    def build(kind):
        rows = []
        for K in strikes:
            moneyness = (price - K) / price
            iv = base_iv * (1 + 0.35 * max(0.0, moneyness)) + 0.04 * abs(moneyness)
            theo = bsm_price(price, K, T, iv, option_type=kind)
            half = max(0.01, theo * rng.uniform(0.02, 0.07))
            bid = max(0.0, round(theo - half, 2))
            ask = round(theo + half, 2)
            liq = np.exp(-6 * abs(moneyness))
            rows.append({
                "strike": float(K),
                "bid": bid,
                "ask": ask,
                "lastPrice": round(theo, 2),
                "impliedVolatility": round(iv, 4),
                "openInterest": int(rng.integers(0, 2500) * liq),
                "volume": int(rng.integers(0, 900) * liq),
            })
        return pd.DataFrame(rows)

    return build("put"), build("call")


def demo_info(symbol):
    rng = np.random.default_rng(_seed(symbol, 5))
    price = demo_last_price(symbol)
    info = {
        "currentPrice": price,
        "targetMedianPrice": round(price * rng.uniform(0.85, 1.45), 2),
        "revenueGrowth": float(rng.uniform(-0.05, 0.55)),
        "sector": DEMO_SECTORS[_seed(symbol, 6) % len(DEMO_SECTORS)],
        "marketCap": float(rng.uniform(3, 800)) * 1e9,
    }
    if rng.random() < 0.4:
        info["exDividendDate"] = int((datetime.now() + timedelta(days=int(rng.integers(3, 40)))).timestamp())
    return info


def demo_fast(symbol):
    return demo_last_price(symbol), demo_info(symbol)["marketCap"]


def demo_earnings(symbol):
    rng = np.random.default_rng(_seed(symbol, 7))
    if rng.random() < 0.65:
        return datetime.now() + timedelta(days=int(rng.integers(4, 45)))
    return None


def demo_news(symbol):
    rng = np.random.default_rng(_seed(symbol, 8))
    pool = DEMO_HEADLINES_BULL if rng.random() < 0.55 else DEMO_HEADLINES_BEAR
    other = DEMO_HEADLINES_BEAR if pool is DEMO_HEADLINES_BULL else DEMO_HEADLINES_BULL
    return [pool[int(rng.integers(0, 3))], other[int(rng.integers(0, 3))], pool[int(rng.integers(0, 3))]]


def demo_market():
    return {"ndx": 21840.0, "rsi_ndx": 57.0, "dist_ndx": 0.8,
            "vix": 17.4, "btc": 104250.0, "stock_fg": 61, "crypto_fg": 55}


# =====================================================================
# --- DATENSCHICHT ---------------------------------------------------
#  Roh-Funktionen (für Scanner-Threads) + gecachte Wrapper (für UI).
#  Alle sind Demo-fähig über das demo-Flag.
# =====================================================================

def hist_raw(symbol, period="2y", interval="1d", demo=False):
    if demo:
        return demo_history(symbol, period, interval)
    return make_ticker(symbol).history(period=period, interval=interval)


def expiries_raw(symbol, demo=False):
    if demo:
        return demo_expiries(symbol)
    return list(make_ticker(symbol).options)


def chain_raw(symbol, expiry, demo=False):
    if demo:
        return demo_chain(symbol, expiry)
    oc = make_ticker(symbol).option_chain(expiry)
    return oc.puts, oc.calls


def info_raw(symbol, demo=False):
    if demo:
        return demo_info(symbol)
    try:
        return dict(make_ticker(symbol).info or {})
    except Exception:
        return {}


def fast_raw(symbol, demo=False):
    if demo:
        return demo_fast(symbol)
    f = make_ticker(symbol).fast_info
    price = f.get("last_price") or f.get("lastPrice")
    mcap = f.get("market_cap") or f.get("marketCap") or 0
    return price, mcap


def earnings_raw(symbol, demo=False):
    """Nächster Earnings-Termin als datetime (oder None).
    Fix: kein hartkodiertes Jahr mehr - Originaldatum wird durchgereicht."""
    if demo:
        return demo_earnings(symbol)
    try:
        cal = make_ticker(symbol).calendar
        val = None
        if isinstance(cal, dict):
            v = cal.get("Earnings Date")
            if v:
                val = v[0] if isinstance(v, (list, tuple)) else v
        elif cal is not None and hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
            val = cal.loc["Earnings Date"][0]
        if val is None:
            return None
        ts = pd.Timestamp(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(None)
        return ts.to_pydatetime()
    except Exception:
        return None


def news_raw(symbol, demo=False):
    if demo:
        return demo_news(symbol)
    texts = []
    try:
        for n in (make_ticker(symbol).news or [])[:8]:
            c = n.get("content", n) if isinstance(n, dict) else {}
            title = c.get("title") or ""
            summ = c.get("summary") or c.get("description") or ""
            txt = f"{title}. {summ}".strip(". ")
            if len(txt) > 10:
                texts.append(txt)
    except Exception:
        pass
    return texts


# --- Gecachte Wrapper (nur im Haupt-Thread verwenden) ---

@st.cache_data(ttl=600, show_spinner=False)
def fetch_history(symbol, period="2y", interval="1d", demo=False):
    return hist_raw(symbol, period, interval, demo)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_expiries(symbol, demo=False):
    return expiries_raw(symbol, demo)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_chain(symbol, expiry, demo=False):
    return chain_raw(symbol, expiry, demo)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_info(symbol, demo=False):
    return info_raw(symbol, demo)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_earnings(symbol, demo=False):
    return earnings_raw(symbol, demo)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news(symbol, demo=False):
    return news_raw(symbol, demo)


def get_snapshot(symbol, demo=False, cached=True, include_pivots=True):
    """Technisches Gesamtbild eines Symbols.
    Fixes: echte SMA200 (2 Jahre Historie statt 150 Tage),
    Pivots ohne ungültigen '3wk'-Zeitraum.
    include_pivots=False spart im Scanner den Wochen-Daten-Abruf."""
    h = fetch_history if cached else hist_raw
    e = fetch_expiries if cached else expiries_raw
    er = fetch_earnings if cached else earnings_raw
    try:
        hist = h(symbol, "2y", "1d", demo)
    except Exception:
        return None
    if hist is None or len(hist) < 30:
        return None
    close = hist["Close"]
    price = float(close.iloc[-1])
    rsi = float(calculate_rsi(close).iloc[-1])
    if len(close) >= 200:
        sma200 = float(close.rolling(200).mean().iloc[-1])
        sma200_real = True
    else:
        sma200 = float(close.mean())
        sma200_real = False
    uptrend = price > sma200
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    lower_band = float((sma20 - 2 * std20).iloc[-1]) if len(close) >= 20 else price * 0.9
    atr = float((hist["High"] - hist["Low"]).rolling(14).mean().iloc[-1]) if len(hist) >= 14 else 0.0
    rv30 = realized_vol(close, 30)
    if include_pivots:
        try:
            wk = h(symbol, "6mo", "1wk", demo)
        except Exception:
            wk = None
        pivots = calculate_pivots(hist, wk)
    else:
        pivots = None
    try:
        expiries = e(symbol, demo)
    except Exception:
        expiries = []
    try:
        earn = er(symbol, demo)
    except Exception:
        earn = None
    return {
        "symbol": symbol, "price": price, "rsi": rsi,
        "sma200": sma200, "sma200_real": sma200_real, "uptrend": uptrend,
        "near_lower": price <= lower_band * 1.02, "atr": atr,
        "rv30": rv30, "pivots": pivots, "expiries": expiries, "earnings": earn,
    }


# =====================================================================
# --- RISIKO-BRIEFING -------------------------------------------------
#  Tiefenprüfung EINES ausgewählten Setups. Jeder Check bewertet gegen
#  genau diesen Strike und diesen Verfall - nicht allgemein die Aktie.
#  Jeder Befund liefert eine Ampel und einen Klartext-Satz.
# =====================================================================

OK, WARN, RISK, INFO = "ok", "warn", "risk", "info"
FLAG_ICON = {OK: "🟢", WARN: "🟡", RISK: "🔴", INFO: "⚪"}
FLAG_COLOR = {OK: "#10b981", WARN: "#eab308", RISK: "#ef4444", INFO: "#6b7280"}


def _f(titel, ampel, kern, text, **extra):
    return {"titel": titel, "ampel": ampel, "kern": kern, "text": text, **extra}


def _md_b(s):
    """**fett** -> <b>fett</b>, damit die Befunde auch im HTML-Block wirken."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", str(s))


def check_gap_risk(close, puffer_pct):
    """Größter Tagesverlust der letzten 12 Monate gegen den Puffer.
    Ein Gap überspringt jeden Puffer - dagegen hilft kein Delta."""
    r = pd.Series(close).pct_change().dropna().tail(252)
    if len(r) < 30:
        return None
    worst = float(r.min() * 100)
    tief = abs(worst)
    if tief < puffer_pct * 0.7:
        ampel = OK
        text = (f"Der schwärzeste Tag der letzten 12 Monate kostete {worst:.1f} %. "
                f"Dein Puffer von {puffer_pct:.1f} % hätte auch das aufgefangen.")
    elif tief < puffer_pct:
        ampel = WARN
        text = (f"Größter Tagesverlust der letzten 12 Monate: {worst:.1f} % – dein Puffer "
                f"liegt bei {puffer_pct:.1f} %. Das passt, aber ohne Reserve.")
    else:
        ampel = RISK
        text = (f"Größter Tagesverlust der letzten 12 Monate: {worst:.1f} %, dein Puffer "
                f"nur {puffer_pct:.1f} %. Ein vergleichbarer Tag reißt den Strike auf einen "
                f"Schlag – über Nacht, ohne Chance auf Reaktion.")
    return _f("Gap-Risiko", ampel, f"{worst:.1f} % schlechtester Tag", text, worst=worst)


def check_buffer_history(close, dte, puffer_pct, delta):
    """Realitätsabgleich zum Black-Scholes-Delta: Wie oft wäre dieser Puffer
    in den letzten 2 Jahren tatsächlich gerissen worden?"""
    n = max(1, int(round(dte * 252 / 365)))
    s = pd.Series(close).dropna()
    if len(s) < n + 60:
        return None
    fwd = (s.shift(-n) / s - 1).dropna()
    if fwd.empty:
        return None
    quote = float((fwd < -puffer_pct / 100).mean() * 100)
    treffer = int((fwd < -puffer_pct / 100).sum())
    worst = float(fwd.min() * 100)
    modell = float(delta * 100)
    if quote <= max(1.0, modell):
        ampel = OK
        fazit = "Das Modell rechnet also eher konservativ – die Historie stützt den Puffer."
    elif quote <= modell * 1.6 + 2:
        ampel = WARN
        fazit = "Die Historie war etwas rauer als das Modell. Vertretbar, aber kein Selbstläufer."
    else:
        ampel = RISK
        fazit = ("Die Historie war deutlich rauer als das Modell. Black-Scholes unterschätzt "
                 "diesen Wert – das Delta wiegt dich hier in falscher Sicherheit.")
    text = (f"In {len(fwd)} überlappenden {dte}-Tage-Fenstern der letzten 2 Jahre lag der Kurs "
            f"{treffer}× mehr als {puffer_pct:.1f} % tiefer, das sind **{quote:.1f} %**. "
            f"Black-Scholes veranschlagt {modell:.1f} % Andienungsrisiko. "
            f"Schlechtestes Fenster: {worst:.1f} %. {fazit}")
    return _f("Puffer im Praxistest", ampel, f"{quote:.1f} % statt {modell:.1f} % (Modell)", text)


def check_earnings(earn_date, exp_date, today, gap_finding, puffer_pct):
    """Zahlen vor Verfall sind der häufigste Grund für Übernacht-Lücken."""
    if not earn_date:
        return _f("Termine: Earnings", OK, "keine Zahlen im Zeitfenster",
                  "Vor deinem Verfallstag stehen keine Quartalszahlen an. Der häufigste "
                  "Auslöser für Kurslücken fällt damit weg.")
    ed = earn_date.date() if hasattr(earn_date, "date") else earn_date
    if not (today <= ed <= exp_date):
        wann = "bereits gelaufen" if ed < today else f"erst am {ed.strftime('%d.%m.%Y')}"
        return _f("Termine: Earnings", OK, f"außerhalb ({wann})",
                  f"Die nächsten Zahlen sind {wann} und liegen damit außerhalb der Laufzeit "
                  f"bis {exp_date.strftime('%d.%m.%Y')}.")
    tage_vor = (exp_date - ed).days
    schlimm = gap_finding and abs(gap_finding.get("worst", 0)) >= puffer_pct
    ampel = RISK if schlimm else WARN
    zusatz = ("Und die Aktie hat in den letzten 12 Monaten bereits einen Tagesverlust "
              "größer als dein Puffer gezeigt – genau so sieht ein Earnings-Unfall aus."
              if schlimm else
              "Die erhöhte Prämie vor Zahlen ist keine Gratis-Rendite, sondern exakt die "
              "Bezahlung für dieses Gap-Risiko.")
    return _f("Termine: Earnings", ampel,
              f"Zahlen am {ed.strftime('%d.%m.%Y')}",
              f"Die Quartalszahlen fallen **{tage_vor} Tage vor deinen Verfall** und damit "
              f"mitten in die Laufzeit. {zusatz}")


@st.cache_data(ttl=600, show_spinner=False)
def iv_term_curve(symbol, price, demo=False):
    """ATM-Vola über mehrere Verfallstage. Springt sie in einem einzelnen
    Verfall nach oben, preist der Markt dort ein Ereignis ein."""
    out = []
    today = date.today()
    try:
        expiries = fetch_expiries(symbol, demo)
    except Exception:
        return out
    for exp in list(expiries)[:8]:
        try:
            d = datetime.strptime(exp, "%Y-%m-%d").date()
        except Exception:
            continue
        dte = (d - today).days
        if not (1 <= dte <= 120):
            continue
        try:
            puts, _calls = fetch_chain(symbol, exp, demo)
            iv = atm_iv_from_chain(puts, price)
        except Exception:
            continue
        if iv:
            out.append({"expiry": exp, "dte": dte, "iv": float(iv)})
    return out


def check_iv_event(curve, target_expiry):
    """Event-Prämie: Zielverfall gegen den Median der übrigen Verfallstage."""
    if len(curve) < 3:
        return None
    tgt = next((c for c in curve if c["expiry"] == target_expiry), None)
    if not tgt:
        return None
    andere = [c["iv"] for c in curve if c["expiry"] != target_expiry]
    ref = float(np.median(andere))
    if ref <= 0:
        return None
    ratio = tgt["iv"] / ref
    aufschlag = (ratio - 1) * 100
    if ratio >= 1.25:
        ampel, fazit = RISK, ("Der Markt preist ziemlich eindeutig ein Ereignis in genau dein "
                              "Zeitfenster. Such nach dem Grund, bevor du verkaufst – Zahlen, "
                              "Zulassung, Urteil oder Übernahme.")
    elif ratio >= 1.12:
        ampel, fazit = WARN, ("Ein erkennbarer Aufschlag gegenüber den Nachbar-Verfallstagen. "
                              "Da ist etwas terminiert, das die anderen Laufzeiten nicht haben.")
    elif ratio <= 0.92:
        ampel, fazit = OK, ("Dein Verfall ist sogar ruhiger bepreist als das Umfeld – ein "
                            "Hinweis darauf, dass in dieser Laufzeit nichts Bekanntes ansteht.")
    else:
        ampel, fazit = OK, ("Unauffällig. Die Vola deines Verfalls liegt im Rahmen der übrigen "
                            "Laufzeiten, es ist also kein Sondertermin eingepreist.")
    return _f("Event-Prämie in der Vola", ampel, f"{aufschlag:+.0f} % vs. Nachbar-Verfälle",
              f"Die ATM-Vola deines Verfalls liegt bei {tgt['iv'] * 100:.1f} %, der Median der "
              f"übrigen Verfallstage bei {ref * 100:.1f} % – ein Aufschlag von "
              f"**{aufschlag:+.0f} %**. {fazit}")


def check_ex_div(info, exp_date, today):
    """Ex-Dividende: mechanischer Kursabschlag innerhalb der Laufzeit."""
    raw = info.get("exDividendDate")
    if not raw:
        return None
    try:
        ed = (datetime.fromtimestamp(int(raw)).date() if isinstance(raw, (int, float))
              else pd.Timestamp(raw).date())
    except Exception:
        return None
    if not (today <= ed <= exp_date):
        return None
    return _f("Termine: Ex-Dividende", INFO, f"Ex-Tag am {ed.strftime('%d.%m.%Y')}",
              f"Am {ed.strftime('%d.%m.%Y')} notiert die Aktie ex Dividende und fällt an dem Tag "
              f"planmäßig um die Ausschüttung. Das ist kein Unfall, sondern Mechanik – aber es "
              f"frisst einen Teil deines Puffers und passiert innerhalb deiner Laufzeit.")


def check_valuation(info, strike, price):
    """Analysten-Kursziel gegen den Strike, nicht gegen den Kurs."""
    target = info.get("targetMedianPrice") or 0
    if not target or not price:
        return None
    if target < strike:
        return _f("Kursziel vs. Strike", RISK, f"Ziel {target:.0f} $ unter Strike {strike:.0f} $",
                  f"Das mittlere Analysten-Kursziel liegt bei {target:.2f} $ und damit **unter "
                  f"deinem Strike von {strike:.2f} $**. Du verkaufst eine Andienung auf einem "
                  f"Niveau, das der Markt schon nicht mehr für fair hält.")
    if target < price:
        return _f("Kursziel vs. Strike", WARN, f"Ziel {target:.0f} $ unter Kurs {price:.0f} $",
                  f"Das Kursziel ({target:.2f} $) liegt unter dem aktuellen Kurs ({price:.2f} $), "
                  f"aber noch über deinem Strike ({strike:.2f} $). Die Analysten sehen "
                  f"Rückschlagpotenzial – dein Puffer deckt es bislang ab.")
    return _f("Kursziel vs. Strike", OK, f"Ziel {target:.0f} $ über Kurs",
              f"Das mittlere Kursziel liegt bei {target:.2f} $ und damit über Kurs "
              f"({price:.2f} $) und Strike ({strike:.2f} $).")


def check_short_interest(info):
    sp = info.get("shortPercentOfFloat")
    if not sp:
        return None
    pct = float(sp) * 100
    if pct >= 15:
        ampel, fazit = RISK, ("Das ist Squeeze- und Absturzterritorium: Solche Werte bewegen sich "
                              "in beide Richtungen brutal und ohne Vorwarnung.")
    elif pct >= 8:
        ampel, fazit = WARN, "Erhöht. Rechne mit heftigeren Ausschlägen als bei einem Standardwert."
    else:
        return None
    return _f("Short Interest", ampel, f"{pct:.1f} % des Free Float",
              f"**{pct:.1f} %** des frei handelbaren Bestands sind leerverkauft. {fazit}")


def check_news(texts):
    status, zeile, score = keyword_sentiment(texts)
    if not texts:
        return _f("News-Stimmung", INFO, "keine Meldungen abrufbar",
                  "Yahoo liefert für diesen Wert gerade keine Schlagzeilen. Kein Entwarnungs-, "
                  "sondern schlicht ein Datenproblem – schau vor dem Trade selbst nach.")
    if status == "Bearish":
        ampel = WARN
        fazit = ("Die Schlagzeilen kippen ins Negative. Lies sie unten selbst – die Zählung "
                 "erkennt Wörter, nicht Bedeutung.")
    elif status == "Bullish":
        ampel = OK
        fazit = "Die Schlagzeilen tendieren positiv."
    else:
        ampel = INFO
        fazit = "Die Schlagzeilen geben kein klares Bild."
    return _f("News-Stimmung", ampel, f"{status} ({len(texts)} Meldungen)",
              f"{zeile.split(': ', 1)[0]}. {fazit}")


def build_briefing(res, demo=False):
    """Sammelt alle Befunde zu einem ausgewählten Setup."""
    symbol = res["symbol"]
    exp_date = datetime.strptime(res["expiry"], "%Y-%m-%d").date()
    today = date.today()

    try:
        hist = fetch_history(symbol, "2y", "1d", demo)
        close = hist["Close"] if hist is not None and not hist.empty else pd.Series(dtype=float)
    except Exception:
        close = pd.Series(dtype=float)
    info = fetch_info(symbol, demo)
    news = fetch_news(symbol, demo)
    try:
        earn = fetch_earnings(symbol, demo)
    except Exception:
        earn = None
    curve = iv_term_curve(symbol, res["price"], demo)

    gap = check_gap_risk(close, res["puffer"])
    befunde = [f for f in [
        check_earnings(earn, exp_date, today, gap, res["puffer"]),
        check_iv_event(curve, res["expiry"]),
        check_buffer_history(close, res["tage"], res["puffer"], res["delta"]),
        gap,
        check_ex_div(info, exp_date, today),
        check_valuation(info, res["strike"], res["price"]),
        check_short_interest(info),
        check_news(news),
    ] if f]

    n_risk = sum(1 for f in befunde if f["ampel"] == RISK)
    n_warn = sum(1 for f in befunde if f["ampel"] == WARN)
    if n_risk >= 2:
        urteil = ("🔴", "Finger weg", "#ef4444",
                  "Mehrere unabhängige Checks schlagen Alarm. Die Prämie ist hier kein "
                  "Geschenk, sondern eine Risikoprämie – und zwar eine verdiente.")
    elif n_risk == 1:
        urteil = ("🟠", "Nur mit Bedacht", "#f59e0b",
                  "Ein Check schlägt deutlich aus. Lies ihn unten genau und entscheide, ob du "
                  "diesen einen Punkt bewusst in Kauf nimmst.")
    elif n_warn >= 2:
        urteil = ("🟡", "Vertretbar, aber beobachten", "#eab308",
                  "Kein K.-o.-Kriterium, aber mehrere gelbe Punkte. Kleinere Position oder "
                  "engere Kontrolle wären angemessen.")
    else:
        urteil = ("🟢", "Keine Auffälligkeiten", "#10b981",
                  "Die Checks finden nichts, was gegen dieses Setup spricht. Das ist keine "
                  "Garantie – nur die Abwesenheit bekannter Warnzeichen.")

    return {"res": res, "befunde": befunde, "urteil": urteil, "news": news,
            "curve": curve, "n_risk": n_risk, "n_warn": n_warn}


# =====================================================================
# --- WATCHLISTEN -----------------------------------------------------
# =====================================================================

SECTOR_ETFS = ["XLE", "XLF", "XLK", "XLV", "XLY", "XLP", "XLI", "XLB",
               "XLU", "XLRE", "XLC", "XBI", "GDX", "ARKK", "SPY", "QQQ", "IWM"]

FAST_LIST = ["NVDA", "TSLA", "PLTR", "AMD", "SMCI", "ARM", "MARA", "COIN",
             "MSTR", "AI", "SNOW", "U", "PATH", "AFRM", "RIVN", "SHOP", "SQ",
             "PYPL", "NET", "CRWD", "AAPL", "MSFT", "GOOGL", "AMZN", "META",
             "AVGO", "VRTX", "COST", "NFLX", "ADBE", "LIN", "V", "MA", "UNH",
             "JPM", "GS", "CAT", "DE", "LRCX", "ASML"]

BACKUP_LIST = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "GOOGL", "AMZN", "META"]


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_tickers():
    try:
        url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        resp = http_get(url)
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text))
        tickers = [str(t).replace(".", "-") for t in df["Symbol"].tolist()]
        extra = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "GOOGL", "AMZN",
                 "META", "COIN", "MSTR", "HOOD", "PLTR", "SQ"]
        return sorted(set(tickers + extra))
    except Exception:
        return BACKUP_LIST


def build_universe(scan_mode, fast_mode, demo):
    if demo or fast_mode:
        base = FAST_LIST
    elif scan_mode == "Nur Sektor-ETFs":
        return list(SECTOR_ETFS)
    elif scan_mode == "Alles kombinieren":
        base = sorted(set(get_sp500_tickers() + SECTOR_ETFS))
    else:
        base = get_sp500_tickers()
    if not demo and not fast_mode:
        return base
    if scan_mode == "Nur Sektor-ETFs":
        return list(SECTOR_ETFS)
    if scan_mode == "Alles kombinieren":
        return sorted(set(base + SECTOR_ETFS))
    return list(base)


# =====================================================================
# --- PERSISTENZ: DEPOT & TRADE-JOURNAL -------------------------------
# =====================================================================

DEFAULT_DEPOT = {
    "LRCX": [100, 210.0], "MU": [100, 390.0], "AFRM": [100, 76.0],
    "ELF": [100, 109.0], "ETSY": [100, 67.0], "GTLB": [100, 41.0],
    "GTM": [100, 17.0], "HIMS": [100, 36.0], "HOOD": [100, 120.0],
    "JKS": [100, 50.0], "NVO": [100, 97.0], "RBRK": [100, 70.0],
    "SE": [100, 170.0], "TTD": [100, 102.0],
}


def load_depot():
    try:
        if DEPOT_FILE.exists():
            data = json.loads(DEPOT_FILE.read_text())
            return {str(k).upper(): [int(v[0]), float(v[1])] for k, v in data.items()}
    except Exception:
        pass
    return dict(DEFAULT_DEPOT)


def save_depot(depot_dict):
    try:
        DEPOT_FILE.write_text(json.dumps(depot_dict, indent=2))
        return True
    except Exception:
        return False


JOURNAL_COLS = ["Datum", "Symbol", "Typ", "Strike", "Verfall", "Prämie",
                "Delta", "Yield p.a. %", "Status", "Ergebnis $", "Notiz"]


def load_journal():
    try:
        if JOURNAL_FILE.exists():
            df = pd.read_csv(JOURNAL_FILE)
            for c in JOURNAL_COLS:
                if c not in df.columns:
                    df[c] = "" if c in ("Datum", "Symbol", "Typ", "Verfall", "Status", "Notiz") else 0.0
            return df[JOURNAL_COLS]
    except Exception:
        pass
    return pd.DataFrame(columns=JOURNAL_COLS)


def save_journal(df):
    try:
        df.to_csv(JOURNAL_FILE, index=False)
        return True
    except Exception:
        return False


def journal_add(entry):
    df = load_journal()
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    return save_journal(df)


# =====================================================================
# --- HILFETEXTE (Tooltips der Sidebar) -------------------------------
#     Aufbau je Text: Was macht der Filter · Empfehlung · Warum
# =====================================================================

H_DEMO = """
Erzeugt deterministische Testdaten (Kurse, Option-Chains, News). Die App ist
damit komplett ohne Internet und ohne Yahoo prüfbar.

**Empfehlung:** AUS für echte Entscheidungen. AN zum Ausprobieren oder wenn
Yahoo gerade drosselt.

**Warum:** Die Zahlen sind synthetisch, laufen aber durch dieselben Formeln.
Ideal, um die Filterlogik zu verstehen, ohne in Rate-Limits zu laufen –
Cloud-Server werden von Yahoo regelmäßig ausgesperrt.
"""

H_FAST = """
Scannt statt des vollen Universums nur die 40 liquidesten Standardwerte.

**Empfehlung:** AN für den ersten Blick am Morgen, AUS für die eigentliche
Trade-Suche.

**Warum:** Ein Vollscan zieht pro Ticker mehrere Abfragen (Chain, Historie,
Stammdaten) und dauert 2–5 Minuten. Der Schnell-Modus liefert in etwa
20 Sekunden ein Bild – findet dafür naturgemäß keine Nischenwerte.
"""

H_UNIVERSE = """
Legt fest, welches Universum durchsucht wird.

* **S&P 500 & Tech** – Einzelaktien, größte Auswahl, höchste Prämien
* **Nur Sektor-ETFs** – XLK, XLF, XLE & Co.: keine Einzelwert-Bomben, keine Earnings
* **Alles kombinieren** – beides zusammen

**Empfehlung:** ETFs zum Einstieg, Einzelaktien wenn du bewusst bestimmte
Werte ins Depot nehmen willst.

**Warum:** Bei einem Cash-Secured Put kaufst du im Ernstfall die Aktie. Ein
breiter ETF fällt selten über Nacht 30 %, eine Einzelaktie nach schlechten
Zahlen schon.
"""

H_PUFFER = """
Mindestabstand zwischen aktuellem Kurs und Strike. Bei 12 % und Kurs 100 $
werden nur Strikes bis 88 $ berücksichtigt.

**Empfehlung:** 10–15 % bei 30–45 Tagen Laufzeit.

**Warum:** Der Puffer ist dein Sicherheitsabstand bis zur Andienung. Unter
8 % wirst du bei jedem normalen Rücksetzer angedient. Über 20 % bleibt kaum
noch Prämie übrig, die den Aufwand lohnt. Achtung: Bei aktiver
Regime-Automatik wird dieser Wert in nervösen Marktphasen automatisch erhöht.
"""

H_YIELD = """
Annualisierte Prämienrendite, gerechnet auf das gebundene Kapital
(Strike × 100).

**Empfehlung:** 8–15 %.

**Warum:** Unter etwa 5 % lohnt das Andienungsrisiko nicht – so viel bekommst
du am Geldmarkt praktisch risikofrei. Über 25 % ist meist ein Warnsignal:
So viel Prämie zahlt der Markt nur, wenn er ein Ereignis einpreist (Bilanz,
Übernahme, Prozess). Setz den Wert also **nicht zu hoch** – sonst filterst du
genau die soliden Kandidaten weg und behältst die Wackelkandidaten.
"""

H_DTE = """
Restlaufzeit der Option in Tagen (Days To Expiration). Der Scanner prüft
alle Verfallstermine in dieser Spanne und nimmt je Wert den besten.

**Empfehlung:** 30 bis 45 Tage.

**Warum:** In diesem Fenster ist der Zeitwertverfall pro Tag am effizientesten.
Unter 15 Tagen ist die Prämie mickrig und das Gamma-Risiko hoch – kleine
Kursbewegungen reißen die Position dann schnell ins Minus. Über 60 Tagen
bindest du dein Kapital sehr lange für vergleichsweise wenig Zusatzprämie.
"""

H_DELTA = """
Delta entspricht grob der Wahrscheinlichkeit, dass die Option im Geld
verfällt – du also angedient wirst. 0,30 heißt rund 30 % Andienungs-
wahrscheinlichkeit, also etwa 70 % POP.

**Empfehlung:** 0,20–0,30. Konservativ: 0,15.

**Warum:** Das ist der direkteste Risikoregler der App. Niedriges Delta heißt
weit aus dem Geld: sicher, aber wenig Prämie. Über 0,35 wirst du statistisch
bei jedem dritten Trade angedient – das ist nur in Ordnung, wenn du die Aktie
tatsächlich im Depot haben möchtest.
"""

H_PRICE = """
Kursspanne der zu scannenden Aktien.

**Empfehlung:** 40 $ bis 600 $.

**Warum:** Unter etwa 30 $ sind die Prämien absolut so klein, dass Gebühren
einen spürbaren Teil auffressen. Nach oben ist es eine reine Kapitalfrage:
Ein Put auf einen 900-$-Wert bindet 90.000 $ je Kontrakt. Stell das Maximum
so ein, dass ein einzelner Kontrakt bequem in dein Depot passt.
"""

H_MCAP = """
Mindest-Börsenwert des Unternehmens in Milliarden Dollar.

**Empfehlung:** 20 Mrd. $ und mehr.

**Warum:** Große Unternehmen haben liquidere Optionsmärkte, engere Spreads und
gehen nicht über Nacht pleite. Bei Small Caps unter 5 Mrd. $ ist die Prämie
verlockend – aber genau dort passieren die Minus-40-%-Tage. Hinweis: Für ETFs
greift dieser Filter nicht.
"""

H_OI = """
Open Interest: Anzahl offener Kontrakte in genau dieser Option.

**Empfehlung:** mindestens 50, besser 100.

**Warum:** Der beste Liquiditätsindikator. Bei Open Interest unter 20 findest
du keinen Käufer zu einem fairen Preis – weder beim Einstieg noch, was
deutlich schlimmer ist, beim vorzeitigen Schließen der Position. Du sitzt dann
in der Option fest, bis sie ausläuft.
"""

H_SPREAD = """
Abstand zwischen Geld- und Briefkurs, in Prozent der Mitte.

**Empfehlung:** maximal 10–15 %.

**Warum:** Der Spread ist ein garantierter Verlust, den du beim Ein- und
Ausstieg bezahlst. Bei 20 % Spread verschenkst du ein Fünftel deiner Prämie an
den Market Maker, bevor der Trade überhaupt läuft. Die App rechnet die Prämie
zwar bewusst konservativ, ein enger Spread bleibt trotzdem Pflicht.
"""

H_EM = """
Verhältnis deines Puffers zum Expected Move – also zu der Kursbewegung, die
der Optionsmarkt bis zum Verfall selbst einpreist. 1,0 bedeutet: Dein Puffer
entspricht exakt der erwarteten Schwankung.

**Empfehlung:** 1,25–1,5.

**Warum:** Der ehrlichste Filter der App. Ein 12-%-Puffer klingt sicher – bei
einer hochvolatilen Aktie mit 15 % Expected Move ist er es nicht. Dieser Wert
normiert deinen Puffer auf die tatsächliche Nervosität des jeweiligen Papiers.
Unter 1,0 verkaufst du Optionen, die der Markt selbst als gefährdet einstuft.
"""

H_VRP = """
Verhältnis von impliziter zu realisierter Volatilität – die
Volatilitätsrisikoprämie. 0 schaltet den Filter ab.

**Empfehlung:** 1,1–1,2.

**Warum:** Als Optionsverkäufer verdienst du daran, dass der Markt die
künftige Schwankung überschätzt. Liegt IV/RV über 1, wird dir mehr Vola
bezahlt, als die Aktie zuletzt tatsächlich geliefert hat – genau die Kante,
von der diese Strategie lebt. Unter 1 verkaufst du zu billig. Vorsicht bei
Extremwerten über 2: Die stammen fast immer von einem bekannten Termin
(Earnings, Zulassung, Urteil).
"""

H_TREND = """
Zeigt nur Aktien, die über ihrer 200-Tage-Linie notieren.

**Empfehlung:** AN, wenn du das Setup ruhig halten willst. AUS, wenn du gezielt
günstig einsammeln möchtest.

**Warum:** Beim Cash-Secured Put wettest du darauf, dass die Aktie nicht
deutlich fällt – in einem intakten Aufwärtstrend arbeitet der Markt für dich.
Umgekehrt liegen die dicksten Prämien bei abgestraften Werten. Dort solltest
du aber wirklich überzeugt sein, dass du die Aktie ins Depot nehmen würdest.
"""

H_EARN = """
Filtert alle Kandidaten heraus, deren Quartalszahlen vor dem Verfallstag
liegen.

**Empfehlung:** AN lassen.

**Warum:** Earnings sind der häufigste Grund für Kurslücken von 10–20 % über
Nacht. Dagegen hilft kein Puffer und kein Stop, weil der Kurs die Lücke
überspringt. Die höhere Prämie vor Zahlen ist keine Gratis-Rendite, sondern
exakt die Bezahlung für dieses Gap-Risiko. Nur bewusst und in kleiner Größe
abschalten.
"""

H_REGIME = """
Verschärft Puffer und EM-Sicherheit automatisch, wenn das Dashboard oben
Alarm oder Überhitzung meldet (hoher VIX, überkaufter Nasdaq).

**Empfehlung:** AN lassen.

**Warum:** Genau dann, wenn die Prämien am verlockendsten aussehen, ist das
Risiko am größten. Die Automatik zwingt dich in nervösen Phasen zu mehr
Abstand, statt dass du die fetten Prämien einsammelst und beim nächsten
Abverkauf angedient wirst. Ist die Anpassung aktiv, wird sie dir oberhalb des
Scanners eingeblendet.
"""

H_CARDS = """
Wie viele Ergebnis-Karten unter dem Scanner gezeichnet werden. **Kein Filter** –
die Trefferzahl in der Überschrift und der CSV-Export bleiben immer vollständig.

**Empfehlung:** 24 zum Durchsehen, höher wenn du die ganze Breite sehen willst.

**Warum:** Jede Karte ist ein HTML-Block. Ab etwa 60 Karten wird das Nachladen
im Browser spürbar träge, besonders auf dem Handy. Die Sortierung ist nach
Qualität absteigend – die interessanten Setups stehen also ohnehin oben.
"""


# =====================================================================
# --- SIDEBAR ---------------------------------------------------------
# =====================================================================

with st.sidebar:
    st.title("🛡️ Scanner-Setup")

    DEMO = st.toggle("🧪 Demo-Modus (Offline-Daten)", value=False, key="demo_mode", help=H_DEMO)
    fast_mode = st.toggle("⚡ Schnell-Modus (40 Top-Werte)", value=False, key="fast_mode", help=H_FAST)

    scan_mode = st.selectbox("🎯 Markt-Auswahl",
                             ["S&P 500 & Tech", "Nur Sektor-ETFs", "Alles kombinieren"],
                             key="scan_mode_selection", help=H_UNIVERSE)

    with st.expander("📊 Strategie-Parameter", expanded=True):
        otm_puffer_slider = st.number_input("Puffer zum Kurs (%)", 3, 30, 12, key="puffer_sid",
                                            help=H_PUFFER)
        min_yield_pa = st.number_input("Mindestrendite p.a. (%)", 0, 100, 5, key="yield_sid",
                                       help=H_YIELD)
        dte_c1, dte_c2 = st.columns(2)
        with dte_c1:
            dte_min = st.number_input("DTE min", 5, 90, 15, key="dte_min", help=H_DTE)
        with dte_c2:
            dte_max = st.number_input("DTE max", 10, 120, 45, key="dte_max", help=H_DTE)
        max_delta = st.slider("Max. |Delta| (Andienungs-Wkt.)", 0.05, 0.50, 0.30, 0.05,
                              key="delta_sid", help=H_DELTA)
        st.write("Aktienpreis ($)")
        c1, c2 = st.columns(2)
        with c1:
            min_stock_price = st.number_input("Min", 0, 2000, 40, key="p_min", help=H_PRICE)
        with c2:
            max_stock_price = st.number_input("Max", 0, 5000, 600, key="p_max", help=H_PRICE)

    with st.expander("🔍 Qualitäts-Filter", expanded=False):
        min_mkt_cap = st.select_slider("Min. Market Cap (Mrd. $)",
                                       options=[1, 5, 10, 20, 50, 100, 500, 1000],
                                       value=20, key="mkt_cap_sid", help=H_MCAP)
        min_oi = st.number_input("Min. Open Interest", 0, 5000, 50, key="oi_sid", help=H_OI)
        max_spread_pct = st.number_input("Max. Spread (% vom Mid)", 1, 60, 15, key="spread_sid",
                                         help=H_SPREAD)
        min_em_safety = st.slider("Min. EM-Sicherheit (Puffer / Expected Move)",
                                  0.0, 3.0, 1.0, 0.25, key="em_sid", help=H_EM)
        min_vrp = st.slider("Min. IV/RV-Ratio (0 = aus)", 0.0, 2.0, 0.0, 0.1, key="vrp_sid",
                            help=H_VRP)
        only_uptrend = st.checkbox("Nur Aufwärtstrend (SMA 200)", value=False, key="trend_sid",
                                   help=H_TREND)
        exclude_earnings = st.checkbox("Earnings vor Verfall ausschließen", value=True,
                                       key="earn_sid", help=H_EARN)
        regime_auto = st.checkbox("Markt-Regime automatisch einrechnen", value=True,
                                  key="regime_sid", help=H_REGIME)

    max_cards = st.slider("🖥️ Max. Karten anzeigen", 4, 100, 24, 4,
                          key="cards_sid", help=H_CARDS)

    if DEMO:
        st.caption("🧪 Demo aktiv: alle Kurse, Chains & News sind synthetisch.")


# =====================================================================
# --- MARKT-DASHBOARD & REGIME ---------------------------------------
# =====================================================================

@st.cache_data(ttl=300, show_spinner=False)
def fetch_market(demo=False):
    if demo:
        return demo_market()
    out = {"ndx": 0.0, "rsi_ndx": 50.0, "dist_ndx": 0.0, "vix": 20.0,
           "btc": 0.0, "stock_fg": 50, "crypto_fg": 50}
    try:
        h_ndx = make_ticker("^NDX").history(period="3mo")
        if not h_ndx.empty:
            close = h_ndx["Close"]
            out["ndx"] = float(close.iloc[-1])
            sma20 = float(close.rolling(20).mean().iloc[-1])
            out["dist_ndx"] = (out["ndx"] - sma20) / sma20 * 100
            out["rsi_ndx"] = float(calculate_rsi(close).iloc[-1])
    except Exception:
        pass
    try:
        h_vix = make_ticker("^VIX").history(period="5d")
        if not h_vix.empty:
            out["vix"] = float(h_vix["Close"].iloc[-1])
    except Exception:
        pass
    try:
        h_btc = make_ticker("BTC-USD").history(period="5d")
        if not h_btc.empty:
            out["btc"] = float(h_btc["Close"].iloc[-1])
    except Exception:
        pass
    try:
        r = http_get("https://api.alternative.me/fng/")
        out["crypto_fg"] = int(r.json()["data"][0]["value"])
    except Exception:
        pass
    try:
        r = http_get("https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
                     headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            out["stock_fg"] = int(r.json()["fear_and_greed"]["score"])
    except Exception:
        pass
    return out


def classify_regime(mkt):
    """(key, farbe, titel, hinweis, puffer_zuschlag_pp, min_em_floor)"""
    if mkt["dist_ndx"] < -2 or mkt["vix"] > 25:
        return ("alarm", "#e74c3c", "🚨 MARKT-ALARM",
                "Nasdaq-Schwäche / hohe Vola. Defensiv agieren!", 3.0, 1.25)
    if mkt["rsi_ndx"] > 72 or mkt["stock_fg"] > 80:
        return ("hot", "#f39c12", "⚠️ ÜBERHITZT",
                "Korrekturgefahr - keine neuen Puts mit engem Puffer.", 1.5, 1.10)
    return ("ok", "#27ae60", "✅ TRENDSTARK",
            "Marktumfeld konstruktiv. Puts bei Rücksetzern möglich.", 0.0, 0.0)


st.markdown("## 🌍 Globales Markt-Monitoring")
mkt = fetch_market(DEMO)
regime_key, m_color, m_text, m_advice, regime_puffer_add, regime_em_floor = classify_regime(mkt)

if mkt["stock_fg"] <= 45:
    fg_col, fg_label = "#e74c3c", "😨 Angst / Panik"
elif mkt["stock_fg"] <= 55:
    fg_col, fg_label = "#f1c40f", "😐 Neutral"
else:
    fg_col, fg_label = "#27ae60", "🤑 Gier / Euphorie"

st.markdown(f"""
    <div style="background: linear-gradient(90deg, {m_color} 0%, #2c3e50 100%); color: white; padding: 20px; border-radius: 15px; text-align: center; margin-bottom: 25px; box-shadow: 0 4px 15px rgba(0,0,0,0.2);">
        <h2 style="margin:0; font-size: 1.6em; letter-spacing: 1px;">{m_text}</h2>
        <p style="margin:5px 0 0 0; font-size: 1.1em; opacity: 0.9;">{m_advice}</p>
    </div>
""", unsafe_allow_html=True)


def get_card_html(title, value, subtext, color="#3498db"):
    return f"""
    <div style="background-color: #1e2630; border-left: 5px solid {color}; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.3); margin-bottom: 15px;">
        <p style="margin:0; font-size: 0.85em; color: #bdc3c7; text-transform: uppercase; letter-spacing: 1px;">{title}</p>
        <h2 style="margin:5px 0; color: white; font-size: 1.8em;">{value}</h2>
        <p style="margin:0; font-size: 0.9em; color: {color}; font-weight: bold;">{subtext}</p>
    </div>
    """


c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(get_card_html("Nasdaq 100", f"{mkt['ndx']:,.0f}", f"{mkt['dist_ndx']:+.1f}% vs SMA20", "#3498db"), unsafe_allow_html=True)
with c2:
    st.markdown(get_card_html("CNN Fear & Greed", mkt["stock_fg"], fg_label, fg_col), unsafe_allow_html=True)
with c3:
    v_col = "#e74c3c" if mkt["vix"] > 22 else "#27ae60"
    st.markdown(get_card_html("VIX (Angst)", f"{mkt['vix']:.2f}", "HOCH" if mkt["vix"] > 22 else "NORMAL", v_col), unsafe_allow_html=True)

c4, c5, c6 = st.columns(3)
with c4:
    st.markdown(get_card_html("Bitcoin", f"{mkt['btc']:,.0f} $", "Digital Gold", "#f39c12"), unsafe_allow_html=True)
with c5:
    st.markdown(get_card_html("Crypto F&G", mkt["crypto_fg"], "Sentiment", "#9b59b6"), unsafe_allow_html=True)
with c6:
    r_col = "#e74c3c" if mkt["rsi_ndx"] > 70 else "#27ae60"
    st.markdown(get_card_html("Nasdaq RSI", int(mkt["rsi_ndx"]), "HEISS" if mkt["rsi_ndx"] > 70 else "NEUTRAL", r_col), unsafe_allow_html=True)

# Effektive Filter nach Regime-Anpassung
eff_puffer = float(otm_puffer_slider)
eff_min_em = float(min_em_safety)
if regime_auto and regime_key != "ok":
    eff_puffer = otm_puffer_slider + regime_puffer_add
    eff_min_em = max(min_em_safety, regime_em_floor)
    st.info(f"🛡️ Regime-Anpassung aktiv: Puffer {otm_puffer_slider}% → **{eff_puffer:.1f}%**, "
            f"Min. EM-Sicherheit → **{eff_min_em:.2f}x**")


# =====================================================================
# --- SEKTION 1: PROFI-SCANNER ---------------------------------------
# =====================================================================

st.markdown("---")
st.header("🚀 Profi-Scanner: Cash-Secured Puts")

if "profi_scan_results" not in st.session_state:
    st.session_state.profi_scan_results = []
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []
if "dd_pick" not in st.session_state:
    st.session_state.dd_pick = None


# Filterkette in Durchlauf-Reihenfolge. Je Ticker wird der *späteste*
# erreichte Gate gemeldet - das ist der Regler, der den Treffer zuletzt
# gekostet hat. Reihenfolge = Rang, deshalb ist die Liste sortiert relevant.
REJECT_GATES = [
    "Earnings vor Verfall",
    "keine Optionsdaten",
    "IV/RV-Ratio zu niedrig",
    "kein Strike unter dem Puffer",
    "Bid/Ask unbrauchbar",
    "Spread zu weit",
    "Open Interest zu niedrig",
    "IV unbrauchbar",
    "Delta zu hoch",
    "Rendite zu niedrig",
    "EM-Sicherheit zu niedrig",
]
REJECT_RANK = {name: i for i, name in enumerate(REJECT_GATES)}

# Welcher Regler in der Sidebar den jeweiligen Grund entschärft
REJECT_HINTS = {
    "kein Kurs": "— Yahoo liefert keine Daten",
    "Preisfilter": "Aktienpreis Min / Max",
    "Market Cap": "Min. Market Cap",
    "keine Historie": "— Yahoo liefert keine Daten",
    "kein Aufwärtstrend": "Nur Aufwärtstrend (SMA 200)",
    "kein Verfall im DTE-Fenster": "DTE min / DTE max",
    "Earnings vor Verfall": "Earnings vor Verfall ausschließen",
    "keine Optionsdaten": "— Yahoo liefert keine Chain",
    "IV/RV-Ratio zu niedrig": "Min. IV/RV-Ratio",
    "kein Strike unter dem Puffer": "Puffer zum Kurs (%)",
    "Bid/Ask unbrauchbar": "— Option wird faktisch nicht gehandelt",
    "Spread zu weit": "Max. Spread (% vom Mid)",
    "Open Interest zu niedrig": "Min. Open Interest",
    "IV unbrauchbar": "— Yahoo liefert keine IV",
    "Delta zu hoch": "Max. |Delta|",
    "Rendite zu niedrig": "Mindestrendite p.a. (%)",
    "EM-Sicherheit zu niedrig": "Min. EM-Sicherheit",
}


def evaluate_symbol(symbol, params):
    """Prüft ein Symbol über mehrere Verfallstage und liefert das beste
    Setup (oder None). Läuft im Worker-Thread - nur Roh-Datenfunktionen!"""
    demo = params["demo"]
    try:
        if not demo:
            time.sleep(0.35)  # Yahoo-Rate-Limit schonen
        price, mcap = fast_raw(symbol, demo)
        if not price:
            return None, "kein Kurs"
        is_etf = symbol in SECTOR_ETFS
        if not (params["p_min"] <= price <= params["p_max"]):
            return None, "Preisfilter"
        if not is_etf and mcap < params["min_cap"]:
            return None, "Market Cap"

        snap = get_snapshot(symbol, demo=demo, cached=False, include_pivots=False)
        if snap is None:
            return None, "keine Historie"
        if params["only_uptrend"] and not snap["uptrend"]:
            return None, "kein Aufwärtstrend"

        today = date.today()
        expiries = []
        for ds in snap["expiries"]:
            try:
                d = datetime.strptime(ds, "%Y-%m-%d").date()
            except Exception:
                continue
            dte = (d - today).days
            if params["dte_min"] <= dte <= params["dte_max"]:
                expiries.append((ds, d, dte))
        if not expiries:
            return None, "kein Verfall im DTE-Fenster"

        earn = snap["earnings"]
        earn_date = earn.date() if earn else None

        # Tiefster erreichter Filter, damit die Diagnose den wirklich
        # blockierenden Regler nennt statt eines Sammelgrunds.
        deepest = [-1, "kein Strike erfüllt Filter"]

        def reject(reason):
            rank = REJECT_RANK[reason]
            if rank > deepest[0]:
                deepest[0], deepest[1] = rank, reason

        best = None
        for exp_str, exp_date, dte in expiries[:3]:
            if params["excl_earn"] and earn_date and today <= earn_date <= exp_date:
                reject("Earnings vor Verfall")
                continue
            try:
                puts, _calls = chain_raw(symbol, exp_str, demo)
            except Exception:
                reject("keine Optionsdaten")
                continue
            if puts is None or len(puts) == 0:
                reject("keine Optionsdaten")
                continue
            iv_atm = atm_iv_from_chain(puts, price)
            T = dte / 365.0
            em_pct = (iv_atm * np.sqrt(T) * 100) if iv_atm else None
            vrp = (iv_atm / snap["rv30"]) if (iv_atm and snap["rv30"]) else None
            if params["min_vrp"] > 0 and vrp is not None and vrp < params["min_vrp"]:
                reject("IV/RV-Ratio zu niedrig")
                continue

            target_strike = price * (1 - params["puffer"] / 100)
            cand = puts[puts["strike"] <= target_strike].sort_values("strike", ascending=False)
            if len(cand) == 0:
                reject("kein Strike unter dem Puffer")
                continue
            for _, o in cand.head(6).iterrows():
                bid, ask = float(o["bid"]), float(o["ask"])
                if not (np.isfinite(bid) and np.isfinite(ask)) or bid <= 0 or ask <= 0:
                    reject("Bid/Ask unbrauchbar")
                    continue
                mid = (bid + ask) / 2
                spread_pct = (ask - bid) / mid * 100 if mid > 0 else 999
                if spread_pct > params["max_spread"]:
                    reject("Spread zu weit")
                    continue
                oi = o.get("openInterest", 0)
                oi = int(oi) if np.isfinite(oi) else 0
                if oi < params["min_oi"]:
                    reject("Open Interest zu niedrig")
                    continue
                iv = float(o.get("impliedVolatility", np.nan))
                if not np.isfinite(iv) or iv <= 0.01 or iv > 4:
                    iv = iv_atm or 0.0
                    if iv <= 0:
                        reject("IV unbrauchbar")
                        continue
                K = float(o["strike"])
                delta = abs(calculate_bsm_delta(price, K, T, iv))
                if delta > params["max_delta"]:
                    reject("Delta zu hoch")
                    continue
                prem = bid * 0.7 + ask * 0.3  # konservativ Richtung Bid
                y_pa = prem / K * (365 / max(1, dte)) * 100
                if y_pa < params["min_yield"]:
                    reject("Rendite zu niedrig")
                    continue
                puffer_pct = (price - K) / price * 100
                em_safety = (puffer_pct / em_pct) if em_pct else 0.0
                if em_pct and em_safety < params["min_em"]:
                    reject("EM-Sicherheit zu niedrig")
                    continue
                row = {
                    "expiry": exp_str, "tage": dte, "strike": K, "prem": prem,
                    "y_pa": y_pa, "puffer": puffer_pct, "delta": delta,
                    "pop": (1 - delta) * 100, "iv": iv, "iv_atm": iv_atm,
                    "em_pct": em_pct or 0.0, "em_safety": em_safety,
                    "oi": oi, "spread_pct": spread_pct, "vrp": vrp,
                    "be": K - prem,
                }
                if best is None or row["y_pa"] > best["y_pa"]:
                    best = row
                break  # höchster qualifizierender Strike je Verfall reicht

        if best is None:
            return None, deepest[1]

        info = info_raw(symbol, demo)
        analyst_txt, analyst_col = get_analyst_conviction(info)
        sector = info.get("sector") or ("ETF" if is_etf else "—")
        s_val = stars_from(analyst_txt, snap["rsi"], snap["uptrend"], best["vrp"])

        earn_str = earn_date.strftime("%d.%m.%y") if earn_date else "---"
        earn_risk = bool(earn_date and today <= earn_date <= datetime.strptime(best["expiry"], "%Y-%m-%d").date())

        return {
            "symbol": symbol, "price": price, "mkt_cap": mcap / 1e9,
            "rsi": snap["rsi"], "uptrend": snap["uptrend"],
            "sma200_real": snap["sma200_real"], "rv30": snap["rv30"],
            "stars_val": s_val,
            "stars_str": "⭐" * max(1, int(s_val)) if s_val >= 1 else "⚠️",
            "analyst_label": analyst_txt, "analyst_color": analyst_col,
            "sector": sector, "earn": earn_str, "earn_risk": earn_risk,
            **best,
        }, None
    except Exception as exc:
        return None, f"Fehler: {type(exc).__name__}: {exc}"


if st.button("🚀 Profi-Scan starten", key="kombi_scan_pro", use_container_width=True):
    params = {
        "demo": DEMO, "puffer": eff_puffer, "min_yield": float(min_yield_pa),
        "min_cap": min_mkt_cap * 1e9, "p_min": min_stock_price, "p_max": max_stock_price,
        "dte_min": int(dte_min), "dte_max": int(max(dte_min + 1, dte_max)),
        "max_delta": float(max_delta), "min_oi": int(min_oi),
        "max_spread": float(max_spread_pct), "min_em": eff_min_em,
        "min_vrp": float(min_vrp), "only_uptrend": only_uptrend,
        "excl_earn": exclude_earnings,
    }
    universe = build_universe(scan_mode, fast_mode, DEMO)
    universe = sorted(set(str(t).strip().upper() for t in universe if t))
    errors = []
    all_results = []

    # Phase 1: schneller Batch-Preisfilter (nur Live-Modus sinnvoll)
    filtered = universe
    batch_ok = False
    if not DEMO:
        with st.spinner(f"🏁 Phase 1: Batch-Preisfilter für {len(universe)} Ticker..."):
            try:
                kwargs = dict(period="5d", group_by="ticker", threads=True, progress=False)
                try:
                    batch = yf.download(universe, session=SESSION, **kwargs)
                except TypeError:
                    batch = yf.download(universe, **kwargs)
                if batch is not None and not batch.empty:
                    multi = isinstance(batch.columns, pd.MultiIndex)
                    found = []
                    for sym in universe:
                        try:
                            if multi:
                                if sym not in batch.columns.levels[0]:
                                    continue
                                sub = batch[sym]
                            else:
                                sub = batch
                            last = float(sub["Close"].dropna().iloc[-1])
                            if min_stock_price <= last <= max_stock_price:
                                found.append(sym)
                        except Exception:
                            continue
                    filtered = found
                    batch_ok = True
            except Exception as exc:
                errors.append(("BATCH", str(exc)))

    if batch_ok and not filtered:
        st.warning("Phase 1: Kein einziger Ticker liegt in der gewählten Preisspanne - "
                   "bitte Min/Max-Preis anpassen.")
        st.session_state.scan_errors = errors
        st.session_state.profi_scan_results = []
        st.stop()

    st.info(f"🔎 Phase 2: Detail-Analyse für {len(filtered)} Kandidaten "
            f"(Puffer ≥ {params['puffer']:.1f}%, |Δ| ≤ {params['max_delta']:.2f}, "
            f"DTE {params['dte_min']}-{params['dte_max']})")
    progress = st.progress(0)
    status = st.empty()
    workers = 4 if DEMO else 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(evaluate_symbol, s, params): s for s in filtered}
        for i, fut in enumerate(concurrent.futures.as_completed(futures)):
            sym = futures[fut]
            try:
                res, reason = fut.result()
            except Exception as exc:
                res, reason = None, f"Crash: {exc}"
            if res:
                all_results.append(res)
            elif reason:
                errors.append((sym, reason))
            progress.progress((i + 1) / len(filtered))
            if i % 10 == 0:
                status.text(f"Analysiere {i + 1}/{len(filtered)} · Treffer: {len(all_results)}")
    progress.empty()
    status.empty()

    st.session_state.scan_errors = errors
    st.session_state.profi_scan_results = sorted(
        all_results, key=lambda x: (x["stars_val"], x["em_safety"], x["y_pa"]), reverse=True)
    if all_results:
        st.success(f"✅ Scan beendet: {len(all_results)} Setups erfüllen alle Filter.")
    else:
        st.warning("Keine Treffer - Filter lockern (Puffer, Delta, Rendite) oder DTE-Fenster erweitern.")

# --- ERGEBNIS-KARTEN -------------------------------------------------
results = st.session_state.profi_scan_results
if results:
    st.subheader(f"🎯 Top-Setups nach Qualität ({len(results)} Treffer)")

    # Sektor-Klumpen-Warnung
    sec_counts = pd.Series([r["sector"] for r in results]).value_counts()
    if len(results) >= 6 and sec_counts.iloc[0] / len(results) > 0.4:
        st.warning(f"⚠️ Klumpenrisiko: {sec_counts.iloc[0]} von {len(results)} Setups "
                   f"aus dem Sektor **{sec_counts.index[0]}**.")

    if len(results) > max_cards:
        st.caption(f"Zeige die besten **{max_cards}** von {len(results)} Treffern. "
                   f"Regler „Max. Karten anzeigen\" in der Sidebar erhöhen – oder die "
                   f"vollständige Liste unten als Tabelle/CSV öffnen.")

    cols = st.columns(4)
    for idx, res in enumerate(results[:max_cards]):
        with cols[idx % 4]:
            rsi_val = int(res["rsi"])
            rsi_style = ("color:#ef4444;" if rsi_val >= 70
                         else "color:#10b981;" if rsi_val <= 35 else "color:#4b5563;")
            d_col = ("#10b981" if res["delta"] < 0.20
                     else "#f59e0b" if res["delta"] < 0.30 else "#ef4444")
            em_col = ("#10b981" if res["em_safety"] >= 1.5
                      else "#f59e0b" if res["em_safety"] >= 1.0 else "#ef4444")
            status_txt = "🛡️ Trend" if res["uptrend"] else "💎 Dip"
            s_color = "#10b981" if res["uptrend"] else "#3b82f6"
            vrp_txt = f"{res['vrp']:.2f}" if res["vrp"] else "—"
            vrp_col = "#10b981" if (res["vrp"] or 0) >= 1.2 else "#6b7280"
            # Cash-Bedarf je Kontrakt - reine Info aus dem Strike, kein Filter
            secure_txt = f"{res['strike'] * 100:,.0f}$ / Kontrakt"
            border, shadow, bg = (("3px solid #ef4444", "0 4px 12px rgba(239,68,68,0.2)", "#fffcfc")
                                  if res["earn_risk"]
                                  else ("1px solid #e5e7eb", "0 2px 4px rgba(0,0,0,0.05)", "#ffffff"))

            html_code = f"""<div style="background:{bg}; border:{border}; border-radius:12px; padding:15px; margin-bottom:6px; box-shadow:{shadow}; font-family:sans-serif; text-align:left;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;">
<span style="font-size:1.1em; font-weight:800; color:#111827;">{res['symbol']} <span style="font-size:0.8em;">{res['stars_str']}</span></span>
<span style="font-size:0.7em; font-weight:700; color:{s_color}; background:{s_color}10; padding:2px 6px; border-radius:4px;">{status_txt}</span>
</div>
<div style="margin:8px 0;">
<div style="font-size:0.6em; color:#6b7280; font-weight:700; text-transform:uppercase;">Yield p.a. (auf Strike)</div>
<div style="font-size:1.7em; font-weight:900; color:#111827; line-height:1.1;">{res['y_pa']:.1f}%</div>
</div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px;">
<div style="border-left:2px solid #8b5cf6; padding-left:6px;">
<div style="font-size:0.55em; color:#6b7280;">Strike · {res['tage']}d</div>
<div style="font-size:0.85em; font-weight:700;">{res['strike']:.1f}$</div>
</div>
<div style="border-left:2px solid #f59e0b; padding-left:6px;">
<div style="font-size:0.55em; color:#6b7280;">Prämie (konserv.)</div>
<div style="font-size:0.85em; font-weight:700;">{res['prem']:.2f}$</div>
</div>
<div style="border-left:2px solid #3b82f6; padding-left:6px;">
<div style="font-size:0.55em; color:#6b7280;">Puffer / Breakeven</div>
<div style="font-size:0.85em; font-weight:700;">{res['puffer']:.1f}% · {res['be']:.1f}$</div>
</div>
<div style="border-left:2px solid {d_col}; padding-left:6px;">
<div style="font-size:0.55em; color:#6b7280;">Delta · POP</div>
<div style="font-size:0.85em; font-weight:700; color:{d_col};">{res['delta']:.2f} · {res['pop']:.0f}%</div>
</div>
</div>
<div style="background:{em_col}10; padding:5px 8px; border-radius:6px; margin-bottom:8px; border:1px dashed {em_col};">
<div style="display:flex; justify-content:space-between;">
<span style="font-size:0.6em; color:#4b5563; font-weight:bold;">Expected Move:</span>
<span style="font-size:0.7em; font-weight:800; color:{em_col};">±{res['em_pct']:.1f}% · Sicherheit {res['em_safety']:.1f}x</span>
</div>
</div>
<div style="display:flex; justify-content:space-between; font-size:0.62em; color:#4b5563; margin-bottom:6px;">
<span style="background:#f3f4f6; padding:1px 5px; border-radius:3px; {rsi_style} font-weight:700;">RSI {rsi_val}</span>
<span style="color:{vrp_col}; font-weight:700;">IV/RV {vrp_txt}</span>
<span>OI {res['oi']} · Spr. {res['spread_pct']:.0f}%</span>
</div>
<div style="display:flex; justify-content:space-between; font-size:0.62em; color:#4b5563; margin-bottom:8px;">
<span>💵 {secure_txt}</span>
<span style="font-weight:800; color:{'#ef4444' if res['earn_risk'] else '#6b7280'};">{'⚠️' if res['earn_risk'] else '🗓️'} {res['earn']}</span>
</div>
<div style="background:{res['analyst_color']}10; color:{res['analyst_color']}; padding:6px; border-radius:6px; border-left:3px solid {res['analyst_color']}; font-size:0.65em; font-weight:800;">
{res['analyst_label']}<br><span style="font-weight:600; color:#6b7280;">Sektor: {res['sector']}</span>
</div>
</div>"""
            st.markdown(html_code, unsafe_allow_html=True)
            if st.button("🔎 Risiko-Check", key=f"dd_{idx}_{res['symbol']}",
                         use_container_width=True):
                st.session_state.dd_pick = res
                st.rerun()
            if st.button("📒 ins Journal", key=f"jrnl_{idx}_{res['symbol']}", use_container_width=True):
                ok = journal_add({
                    "Datum": date.today().isoformat(), "Symbol": res["symbol"],
                    "Typ": "CSP", "Strike": round(res["strike"], 2),
                    "Verfall": res["expiry"], "Prämie": round(res["prem"], 2),
                    "Delta": round(res["delta"], 2),
                    "Yield p.a. %": round(res["y_pa"], 1),
                    "Status": "Offen", "Ergebnis $": 0.0, "Notiz": "",
                })
                st.toast(f"{'✅' if ok else '❌'} {res['symbol']} {res['strike']:.0f}P → Journal")

    with st.expander("📄 Alle Treffer als Tabelle / CSV-Export"):
        tbl = pd.DataFrame(results)[[
            "symbol", "sector", "price", "strike", "expiry", "tage", "prem",
            "y_pa", "puffer", "delta", "pop", "em_safety", "vrp", "oi",
            "spread_pct", "rsi", "earn", "stars_val"]]
        tbl.columns = ["Symbol", "Sektor", "Kurs", "Strike", "Verfall", "DTE",
                       "Prämie", "Yield p.a.%", "Puffer%", "Delta", "POP%",
                       "EM-Sich.", "IV/RV", "OI", "Spread%", "RSI",
                       "Earnings", "Sterne"]
        st.dataframe(tbl.round(2), use_container_width=True, hide_index=True)
        st.download_button("⬇️ CSV herunterladen", tbl.to_csv(index=False).encode(),
                           "scan_ergebnisse.csv", "text/csv")


# --- RISIKO-BRIEFING zum ausgewählten Setup --------------------------
if st.session_state.dd_pick:
    p = st.session_state.dd_pick
    st.markdown("---")
    h_l, h_r = st.columns([5, 1])
    with h_l:
        st.subheader(f"🔎 Risiko-Briefing · {p['symbol']} {p['strike']:.1f} Put, "
                     f"Verfall {datetime.strptime(p['expiry'], '%Y-%m-%d').strftime('%d.%m.%Y')}")
    with h_r:
        if st.button("✕ schließen", use_container_width=True, key="dd_close"):
            st.session_state.dd_pick = None
            st.rerun()

    with st.spinner(f"Prüfe Termine, Vola-Struktur, Historie und News für {p['symbol']} …"):
        brief = build_briefing(p, DEMO)

    icon, kurz, farbe, satz = brief["urteil"]
    st.markdown(
        f"""<div style="background:linear-gradient(90deg,{farbe} 0%,#2c3e50 100%); color:white;
padding:16px 20px; border-radius:12px; margin-bottom:16px;">
<div style="font-size:1.35em; font-weight:800;">{icon} {kurz}</div>
<div style="opacity:0.92; margin-top:4px;">{satz}</div>
<div style="opacity:0.75; font-size:0.85em; margin-top:6px;">
{brief['n_risk']}× rot · {brief['n_warn']}× gelb · {len(brief['befunde'])} Checks gelaufen</div>
</div>""", unsafe_allow_html=True)

    m = st.columns(5)
    m[0].metric("Prämie", f"{p['prem']:.2f} $", f"{p['y_pa']:.1f} % p.a.")
    m[1].metric("Puffer", f"{p['puffer']:.1f} %", f"Breakeven {p['be']:.2f} $")
    m[2].metric("Delta / POP", f"{p['delta']:.2f}", f"{p['pop']:.0f} % POP")
    m[3].metric("EM-Sicherheit", f"{p['em_safety']:.2f}x", f"±{p['em_pct']:.1f} % erwartet")
    m[4].metric("Laufzeit", f"{p['tage']} Tage", f"OI {p['oi']} · Spread {p['spread_pct']:.0f} %")

    st.markdown("#### Befunde")
    for f in brief["befunde"]:
        c = FLAG_COLOR[f["ampel"]]
        st.markdown(
            f"""<div style="border-left:4px solid {c}; background:{c}12; padding:10px 14px;
border-radius:0 8px 8px 0; margin-bottom:8px;">
<div style="font-weight:800; color:#111827;">{FLAG_ICON[f['ampel']]} {f['titel']}
<span style="font-weight:600; color:#6b7280; font-size:0.85em;"> — {f['kern']}</span></div>
<div style="color:#374151; font-size:0.9em; margin-top:4px; line-height:1.45;">
{_md_b(f['text'])}</div>
</div>""", unsafe_allow_html=True)

    b_l, b_r = st.columns(2)
    with b_l:
        if len(brief["curve"]) >= 3:
            with st.expander("📈 Vola-Terminstruktur (ATM-IV je Verfall)", expanded=False):
                dfc = pd.DataFrame([{"DTE": c["dte"], "ATM-IV %": c["iv"] * 100}
                                    for c in brief["curve"]]).set_index("DTE")
                st.line_chart(dfc)
                st.caption(f"Dein Verfall liegt bei {p['tage']} Tagen. Ein Ausschlag genau dort "
                           "heißt: Der Markt erwartet in diesem Fenster ein Ereignis.")
    with b_r:
        if brief["news"]:
            with st.expander(f"📰 Schlagzeilen ({len(brief['news'])}) – selbst lesen", expanded=False):
                for t in brief["news"][:8]:
                    st.markdown(f"- {str(t)[:220]}")

    st.caption("⚠️ Die Stimmungsbewertung **zählt Signalwörter** in Schlagzeilen – sie versteht "
               "keinen Inhalt und erkennt weder Ironie noch Verneinung noch Kontext. Die "
               "Puffer-Statistik nutzt überlappende Zeitfenster, die Einzelwerte sind also nicht "
               "unabhängig voneinander. Alles Modellwerte, keine Anlageberatung.")


if st.session_state.scan_errors:
    errs = st.session_state.scan_errors
    with st.expander(f"🩺 Diagnose: {len(errs)} Ticker ohne Treffer - welcher Filter blockt?"):
        st.caption("Gezählt wird je Ticker der **späteste** Filter, den ein Kandidat erreicht hat. "
                   "Das ist der Regler, der den Treffer zuletzt gekostet hat - ganz oben steht "
                   "also die Stellschraube mit dem größten Hebel.")
        counts = pd.Series([r for _sym, r in errs]).value_counts()
        agg = counts.rename_axis("Grund").reset_index(name="Ticker")
        agg["Anteil"] = (agg["Ticker"] / len(errs) * 100).round(1)
        agg["Stellschraube"] = agg["Grund"].map(REJECT_HINTS).fillna("—")
        st.dataframe(
            agg.style.format({"Anteil": "{:.1f} %"})
               .bar(subset=["Ticker"], color="#fca5a5"),
            use_container_width=True, hide_index=True)

        st.markdown("**Einzelne Ticker**")
        diag = pd.DataFrame(errs[:120], columns=["Ticker", "Grund"])
        st.dataframe(diag, use_container_width=True, hide_index=True)
        if len(errs) > 120:
            st.caption(f"… {len(errs) - 120} weitere ausgeblendet. "
                       "Die Zählung oben umfasst alle.")


# =====================================================================
# --- SEKTION 2: DEPOT-MANAGER (persistent & editierbar) --------------
# =====================================================================

st.markdown("---")
st.header("🛠️ Depot-Manager: Bestand, Signale & Reparatur")

if "depot_data_cache" not in st.session_state:
    st.session_state.depot_data_cache = None

depot = load_depot()

with st.expander("✏️ Depot bearbeiten (wird in depot.json gespeichert)"):
    depot_df = pd.DataFrame(
        [{"Ticker": k, "Stück": v[0], "Einstand $": v[1]} for k, v in depot.items()])
    edited = st.data_editor(depot_df, num_rows="dynamic", use_container_width=True,
                            hide_index=True, key="depot_editor")
    if st.button("💾 Depot speichern", key="depot_save"):
        new_depot = {}
        for _, r in edited.iterrows():
            sym = str(r.get("Ticker", "")).strip().upper()
            if not sym:
                continue
            try:
                new_depot[sym] = [int(r["Stück"]), float(r["Einstand $"])]
            except Exception:
                continue
        if save_depot(new_depot):
            st.session_state.depot_data_cache = None
            st.success(f"✅ {len(new_depot)} Positionen gespeichert.")
            st.rerun()
        else:
            st.error("Speichern fehlgeschlagen (Schreibrechte prüfen).")

if st.session_state.depot_data_cache is None:
    st.info("📦 Depot-Analyse pausiert, um den Start zu beschleunigen.")
    if st.button("🚀 Depot jetzt analysieren (inkl. Pivot-Check)", use_container_width=True):
        rows, total_val, total_pl = [], 0.0, 0.0
        prog = st.progress(0)
        items = list(depot.items())
        for i, (symbol, (qty, entry)) in enumerate(items):
            try:
                if not DEMO:
                    time.sleep(0.5)
                snap = get_snapshot(symbol, demo=DEMO, cached=True)
                if snap is None:
                    continue
                price, rsi, piv = snap["price"], snap["rsi"], snap["pivots"]
                perf_pct = (price - entry) / entry * 100
                value = price * qty
                pl_abs = (price - entry) * qty
                total_val += value
                total_pl += pl_abs

                news_status, _, _ = keyword_sentiment(fetch_news(symbol, DEMO))
                n_icon = "🟢" if news_status == "Bullish" else "🔴" if news_status == "Bearish" else "🟡"

                info = fetch_info(symbol, DEMO)
                a_txt, _ = get_analyst_conviction(info)
                stars = "⭐" * max(1, int(stars_from(a_txt, rsi, snap["uptrend"], None)))

                s2d = piv.get("S2") if piv else None
                s2w = piv.get("W_S2") if piv else None
                r2d = piv.get("R2") if piv else None
                r2w = piv.get("W_R2") if piv else None

                put_action = "⏳ Warten"
                if rsi < 35 or (s2d and price <= s2d * 1.02):
                    put_action = "🟢 JETZT (S2/RSI)"
                if s2w and price <= s2w * 1.01:
                    put_action = "🔥 EXTREM (Weekly S2)"
                call_action = "⏳ Warten"
                if rsi > 55 and r2d and price >= r2d * 0.98:
                    call_action = "🟢 JETZT (R2/RSI)"

                earn = snap["earnings"]
                rows.append({
                    "Ticker": f"{symbol} {stars}",
                    "Earnings": earn.strftime("%d.%m.%y") if earn else "---",
                    "Stück": qty,
                    "Einstand": f"{entry:.2f} $",
                    "Aktuell": f"{price:.2f} $",
                    "Wert": f"{value:,.0f} $",
                    "P/L %": f"{perf_pct:+.1f}%",
                    "P/L $": f"{pl_abs:+,.0f} $",
                    "News": f"{n_icon} {news_status}",
                    "RSI": int(rsi),
                    "Short Put (Repair)": put_action,
                    "Covered Call": call_action,
                    "S2 Daily": f"{s2d:.2f}" if s2d else "---",
                    "S2 Weekly": f"{s2w:.2f}" if s2w else "---",
                    "R2 Daily": f"{r2d:.2f}" if r2d else "---",
                    "R2 Weekly": f"{r2w:.2f}" if r2w else "---",
                })
            except Exception:
                continue
            finally:
                prog.progress((i + 1) / max(1, len(items)))
        prog.empty()
        st.session_state.depot_data_cache = {"rows": rows, "val": total_val, "pl": total_pl}
        st.rerun()
else:
    cache = st.session_state.depot_data_cache
    ch, cb = st.columns([3, 1])
    with ch:
        pl_col = "🟢" if cache["pl"] >= 0 else "🔴"
        st.subheader(f"📋 Depot-Übersicht · Wert {cache['val']:,.0f} $ · "
                     f"{pl_col} P/L {cache['pl']:+,.0f} $")
    with cb:
        if st.button("🔄 Daten aktualisieren", use_container_width=True):
            st.session_state.depot_data_cache = None
            st.rerun()

    df_depot = pd.DataFrame(cache["rows"])
    if df_depot.empty:
        st.warning("Keine Depot-Daten geladen (Diagnose: Ticker prüfen).")
    else:
        def style_depot_rows(row):
            try:
                perf_val = float(str(row["P/L %"]).replace("%", ""))
            except Exception:
                perf_val = 0
            styles = [""] * len(row)
            if perf_val <= -10:
                styles = ["background-color: rgba(231,76,60,0.2)"] * len(row)
            elif perf_val < 0:
                styles = ["background-color: rgba(231,76,60,0.05)"] * len(row)
            elif perf_val > 5:
                styles = ["background-color: rgba(46,204,113,0.1)"] * len(row)
            if "JETZT" in str(row["Short Put (Repair)"]) or "EXTREM" in str(row["Short Put (Repair)"]):
                styles[df_depot.columns.get_loc("Short Put (Repair)")] = \
                    "background-color:#27ae60; color:white; font-weight:bold;"
            if "JETZT" in str(row["Covered Call"]):
                styles[df_depot.columns.get_loc("Covered Call")] = \
                    "background-color:#2980b9; color:white; font-weight:bold;"
            return styles

        st.dataframe(df_depot.style.apply(style_depot_rows, axis=1),
                     use_container_width=True, height=500, hide_index=True)
        l1, l2, l3, l4 = st.columns(4)
        l1.caption("🔴 **Rot:** stark im Minus (>10%)")
        l2.caption("🟢 **Grün:** Signal für Short Put")
        l3.caption("🔵 **Blau:** Signal für Covered Call")
        l4.caption("⭐ **Sterne:** Analysten-Rating · News = Wort-Heuristik")


# =====================================================================
# --- SEKTION 3: PROFI-ANALYSE & TRADING-COCKPIT ----------------------
# =====================================================================

st.markdown("---")
st.markdown("### 🔍 Profi-Analyse & Trading-Cockpit")

if "cockpit_data" not in st.session_state:
    st.session_state.cockpit_data = None

with st.form("cockpit_form"):
    symbol_input = st.text_input("Ticker Symbol", value="MU").upper().strip()
    submit_button = st.form_submit_button("🚀 Analyse starten / aktualisieren")

if submit_button and symbol_input:
    with st.spinner(f"Erstelle Dashboard für {symbol_input}..."):
        snap = get_snapshot(symbol_input, demo=DEMO, cached=True)
        if snap is None:
            st.error(f"Keine Daten für '{symbol_input}' gefunden.")
            st.session_state.cockpit_data = None
        else:
            info = fetch_info(symbol_input, DEMO)
            st.session_state.cockpit_data = {**snap, "info": info,
                                             "analyst": get_analyst_conviction(info)}

if st.session_state.cockpit_data:
    d = st.session_state.cockpit_data

    if d["earnings"]:
        st.info(f"🗓️ Nächste Earnings: {d['earnings'].strftime('%d.%m.%Y')}")

    piv = d["pivots"] or {}
    s2d, s2w = piv.get("S2"), piv.get("W_S2")
    put_action, sig_col = "⏳ Warten", "#7f8c8d"
    if s2w and d["price"] <= s2w * 1.01:
        put_action, sig_col = "🔥 EXTREM (Weekly S2)", "#ff4b4b"
    elif d["rsi"] < 35 or (s2d and d["price"] <= s2d * 1.02):
        put_action, sig_col = "🟢 JETZT (S2/RSI)", "#27ae60"
    st.markdown(f'<div style="padding:10px; border-radius:10px; border:2px solid {sig_col}; text-align:center;"><small>Short Put Signal:</small><br><strong style="font-size:20px; color:{sig_col};">{put_action}</strong></div>', unsafe_allow_html=True)

    analyst_txt, analyst_col = d["analyst"]
    stars = stars_from(analyst_txt, d["rsi"], d["uptrend"], None)
    ampel_color, ampel_text = "#f1c40f", "NEUTRAL / ABWARTEN"
    if d["rsi"] < 25 or d["rsi"] > 75 or "Warnung" in analyst_txt:
        ampel_color, ampel_text = "#e74c3c", "STOPP / GEFAHR"
    elif stars >= 2.5 and d["uptrend"] and 30 <= d["rsi"] <= 60:
        ampel_color, ampel_text = "#27ae60", "TOP SETUP"
    st.markdown(f'<div style="background-color:{ampel_color}; color:white; padding:15px; border-radius:10px; text-align:center; margin:20px 0; box-shadow:0 4px 6px rgba(0,0,0,0.1);"><h2>● {ampel_text}</h2></div>', unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Kurs", f"{d['price']:.2f} $")
    m2.metric("RSI", int(d["rsi"]))
    trend_label = "🛡️ Trend" if d["uptrend"] else "💎 Dip"
    m3.metric("Phase", trend_label, help=None if d["sma200_real"] else "Achtung: < 200 Handelstage Historie - Durchschnitt statt SMA200")
    m4.metric("RV 30d", f"{d['rv30']*100:.0f}%" if d["rv30"] else "—")
    m5.metric("Qualität", "⭐" * max(1, int(stars)))

    if piv:
        st.markdown("#### 🛡️ Technische Level")
        pc = st.columns(5)
        pc[0].metric("Weekly S2", f"{piv['W_S2']:.2f}$")
        pc[1].metric("Daily S2", f"{piv['S2']:.2f}$")
        pc[2].metric("Pivot P", f"{piv['P']:.2f}$")
        pc[3].metric("Daily R2", f"{piv['R2']:.2f}$")
        pc[4].metric("Weekly R2", f"{piv['W_R2']:.2f}$")

    n_status, n_text, _ = keyword_sentiment(fetch_news(d["symbol"], DEMO))
    st.info(n_text)

    # --- SMART OPTION-CHAIN ---
    st.markdown("---")
    st.markdown("### 🎯 Smart Option-Chain & Expected Move")
    opt_mode = st.radio("Strategie:", ["Put (Cash Secured)", "Call (Covered)"], horizontal=True)
    is_put = "Put" in opt_mode

    today = datetime.now()
    valid_dates = []
    for ds in d["expiries"]:
        try:
            dd = (datetime.strptime(ds, "%Y-%m-%d") - today).days
        except Exception:
            continue
        if 5 <= dd <= 60:
            valid_dates.append(ds)

    if not valid_dates:
        st.warning("Keine Verfallstage im Fenster 5-60 Tage verfügbar.")
    else:
        target_date = st.selectbox("📅 Verfallstag wählen", valid_dates)
        days = max(1, (datetime.strptime(target_date, "%Y-%m-%d") - today).days)
        T = days / 365.0
        try:
            puts, calls = fetch_chain(d["symbol"], target_date, DEMO)
        except Exception as exc:
            puts, calls = None, None
            st.error(f"Option-Chain konnte nicht geladen werden: {exc}")

        chain = puts if is_put else calls
        if chain is not None and len(chain) > 0:
            iv_atm = atm_iv_from_chain(chain, d["price"])
            if iv_atm:
                expected_move = d["price"] * iv_atm * np.sqrt(T)
                lower_em, upper_em = d["price"] - expected_move, d["price"] + expected_move
                vrp_here = (iv_atm / d["rv30"]) if d["rv30"] else None
                e1, e2, e3 = st.columns(3)
                e1.metric("Expected Move (±)", f"{expected_move:.2f} $", f"{iv_atm*100:.1f}% IV")
                e2.metric("IV / RV (Vola-Prämie)", f"{vrp_here:.2f}" if vrp_here else "—",
                          "attraktiv" if (vrp_here or 0) >= 1.2 else "niedrig")
                e3.warning(f"Range: **{lower_em:.2f}$ — {upper_em:.2f}$**")
            else:
                expected_move, lower_em, upper_em = None, None, None
                st.warning("Keine verwertbare ATM-IV in dieser Chain.")

            # Ex-Dividende (Frühausübungs-Risiko bei Covered Calls)
            if not is_put:
                exd = d["info"].get("exDividendDate")
                if exd:
                    try:
                        exdt = datetime.fromtimestamp(exd) if isinstance(exd, (int, float)) else pd.Timestamp(exd).to_pydatetime()
                        if today <= exdt <= datetime.strptime(target_date, "%Y-%m-%d"):
                            st.error(f"⚠️ Ex-Dividende am {exdt.strftime('%d.%m.%Y')} VOR Verfall - "
                                     "erhöhtes Risiko vorzeitiger Ausübung des Calls!")
                    except Exception:
                        pass

            df = chain.copy()
            df = df[np.isfinite(df["bid"]) & np.isfinite(df["ask"]) & (df["bid"] > 0)]
            df["Mid"] = (df["bid"] + df["ask"]) / 2
            df["Spread %"] = (df["ask"] - df["bid"]) / df["Mid"].replace(0, np.nan) * 100
            iv_fill = iv_atm or 0.4
            df["_iv"] = df["impliedVolatility"].where(
                np.isfinite(df["impliedVolatility"]) & (df["impliedVolatility"] > 0.01), iv_fill)
            df["Delta"] = df.apply(lambda x: calculate_bsm_delta(
                d["price"], x["strike"], T, x["_iv"],
                option_type="put" if is_put else "call"), axis=1)
            df["POP %"] = (1 - df["Delta"].abs()) * 100

            if is_put:
                df = df[df["strike"] < d["price"]].sort_values("strike", ascending=False)
                df["Puffer %"] = (d["price"] - df["strike"]) / d["price"] * 100
                df["EM_Safe"] = df["strike"] < lower_em if lower_em else False
            else:
                df = df[df["strike"] > d["price"]].sort_values("strike", ascending=True)
                df["Puffer %"] = (df["strike"] - d["price"]) / d["price"] * 100
                df["EM_Safe"] = df["strike"] > upper_em if upper_em else False
            df["Yield p.a. %"] = df["Mid"] / df["strike"] * (365 / days) * 100

            def style_rows(row):
                if row["EM_Safe"]:
                    return ["background-color: rgba(16,185,129,0.15)"] * len(row)
                return [""] * len(row)

            show_cols = ["strike", "bid", "ask", "Mid", "Delta", "POP %",
                         "openInterest", "volume", "Spread %", "Puffer %",
                         "Yield p.a. %", "EM_Safe"]
            show_cols = [c for c in show_cols if c in df.columns]
            df_show = df[show_cols].head(14)
            st.dataframe(
                df_show.style.apply(style_rows, axis=1).format({
                    "strike": "{:.2f} $", "bid": "{:.2f} $", "ask": "{:.2f} $",
                    "Mid": "{:.2f} $", "Delta": "{:.2f}", "POP %": "{:.0f}%",
                    "Spread %": "{:.0f}%", "Puffer %": "{:.1f}%",
                    "Yield p.a. %": "{:.1f}%"}),
                use_container_width=True, height=450)
            st.caption("🛡️ **Grün:** Strike außerhalb des Expected Move · **Delta** ≈ Andienungs-Wkt. (Ziel < 0.20-0.30) · "
                       "**POP** = Wahrscheinlichkeit, dass die Option wertlos verfällt.")
        else:
            st.warning("Chain ist leer oder konnte nicht geladen werden.")


# =====================================================================
# --- SEKTION 4: TRADE-JOURNAL ----------------------------------------
# =====================================================================

st.markdown("---")
st.header("📒 Trade-Journal")

journal = load_journal()
if journal.empty:
    st.info("Noch keine Einträge. Aus jedem Scanner-Treffer per Klick "
            "('📒 ins Journal') übernehmen - oder unten manuell ergänzen.")
else:
    closed = journal[journal["Status"].isin(["Geschlossen", "Angedient"])]
    wins = closed[pd.to_numeric(closed["Ergebnis $"], errors="coerce").fillna(0) > 0]
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Einträge", len(journal))
    j2.metric("Offen", int((journal["Status"] == "Offen").sum()))
    j3.metric("Trefferquote", f"{len(wins)/len(closed)*100:.0f}%" if len(closed) else "—")
    j4.metric("Realisiert", f"{pd.to_numeric(closed['Ergebnis $'], errors='coerce').fillna(0).sum():+,.0f} $")

edited_journal = st.data_editor(
    journal, num_rows="dynamic", use_container_width=True, hide_index=True,
    key="journal_editor",
    column_config={
        "Status": st.column_config.SelectboxColumn(
            "Status", options=["Offen", "Geschlossen", "Angedient", "Gerollt"]),
        "Ergebnis $": st.column_config.NumberColumn("Ergebnis $", format="%.2f"),
    })
jc1, jc2 = st.columns([1, 3])
with jc1:
    if st.button("💾 Journal speichern", key="journal_save", use_container_width=True):
        if save_journal(edited_journal):
            st.success("✅ Journal gespeichert.")
        else:
            st.error("Speichern fehlgeschlagen.")
with jc2:
    st.caption("Status pflegen ('Geschlossen'/'Angedient') und 'Ergebnis $' eintragen - "
               "daraus entstehen Trefferquote & realisierte P/L. Datei: trade_journal.csv")

st.markdown("---")
st.caption("⚠️ Alle Kennzahlen (Delta, POP, Expected Move) sind Modellwerte auf Basis "
           "aktueller Marktdaten - keine Garantien und keine Anlageberatung. "
           "Yield p.a. = Prämie / Strike, annualisiert.")
