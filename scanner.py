"""
Erken Momentum Tarayici (Bybit Spot)
------------------------------------
Amac: RSI zaten 80-90'a firlamis, parabolik hale gelmis coin'leri degil,
tam da o harekete BASLAMADAN hemen once yakalamayi denemek.
"""

import os
import time
import logging
import requests
from pybit.unified_trading import HTTP
import pandas as pd
import numpy as np

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
ALERT_COOLDOWN_SEC = 6 * 3600

SETTINGS = {
    "testnet": False,
    "top_n_by_turnover": 100,
    "blacklist_suffixes": ["USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT"],
    "interval": "15",
    "kline_limit": 100,
    "volume_surge_min": 1.6,
    "rsi_early_min": 50,
    "rsi_early_max": 66,
    "ema_fast": 9,
    "ema_slow": 21,
    "ema_cross_lookback": 3,
    "breakout_lookback": 20,
    "bb_period": 20,
    "bb_squeeze_percentile": 25,
    "scan_interval_sec": 300,
    "min_score_to_report": 3,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("MomentumScanner")

session = HTTP(testnet=SETTINGS["testnet"])

_already_alerted = {}


def send_telegram_alert(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        log.warning("Telegram token/chat_id tanimli degil, uyari gonderilemedi.")
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=10)
        if resp.status_code != 200:
            log.error(f"Telegram gonderim hatasi: {resp.status_code} {resp.text}")
    except Exception as e:
        log.error(f"Telegram gonderim hatasi: {e}")


def maybe_alert(hit):
    now = time.time()
    last = _already_alerted.get(hit["symbol"], 0)
    if now - last < ALERT_COOLDOWN_SEC:
        log.info(f"  ({hit['symbol']} icin cooldown aktif, Telegram tekrar gonderilmedi)")
        return
    _already_alerted[hit["symbol"]] = now

    text = (
        f"🚀 *Erken Momentum Sinyali*\n\n"
        f"*{hit['symbol']}*  (skor: {hit['score']}/5)\n"
        f"Fiyat: `{hit['price']}`\n"
        f"RSI: {hit['rsi']}  |  Hacim: x{hit['vol_ratio']}\n\n"
        f"Nedenler:\n" + "\n".join(f"- {r}" for r in hit["reasons"]) +
        f"\n\n_Bu sadece bir tarama sinyalidir, otomatik alim yapilmadi._"
    )
    send_telegram_alert(text)
    log.info(f"Telegram uyarisi gonderildi: {hit['symbol']}")


def get_candidate_symbols():
    resp = session.get_tickers(category="spot")
    tickers = resp.get("result", {}).get("list", [])
    usdt = [t for t in tickers if t["symbol"].endswith("USDT") and t["symbol"] not in SETTINGS["blacklist_suffixes"]]
    usdt.sort(key=lambda x: float(x.get("turnover24h", 0)), reverse=True)
    return [t["symbol"] for t in usdt[:SETTINGS["top_n_by_turnover"]]]


def get_klines(symbol):
    try:
        resp = session.get_kline(category="spot", symbol=symbol, interval=SETTINGS["interval"], limit=SETTINGS["kline_limit"])
        data = resp.get("result", {}).get("list", [])
        if len(data) < 30:
            return None
        df = pd.DataFrame(data, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
        df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
        return df.iloc[::-1].reset_index(drop=True)
    except Exception as e:
        log.debug(f"{symbol} kline hatasi: {e}")
        return None


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def bollinger_width(series, period=20):
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = mid + 2 * std
    lower = mid - 2 * std
    return (upper - lower) / mid


def analyze(symbol, df):
    close = df["close"]
    volume = df["volume"]

    r = rsi(close)
    ema_fast = ema(close, SETTINGS["ema_fast"])
    ema_slow = ema(close, SETTINGS["ema_slow"])
    bb_width = bollinger_width(close, SETTINGS["bb_period"])

    if len(df) < SETTINGS["bb_period"] + 10 or r.isna().iloc[-1] or bb_width.isna().iloc[-5:].any():
        return None

    reasons = []
    score = 0

    avg_vol_20 = volume.iloc[-21:-1].mean()
    last_vol = volume.iloc[-1]
    vol_ratio = last_vol / (avg_vol_20 + 1e-9)
    if vol_ratio >= SETTINGS["volume_surge_min"]:
        score += 1
        reasons.append(f"hacim x{vol_ratio:.1f}")

    rsi_now = r.iloc[-1]
    rsi_prev = r.iloc[-4]
    if SETTINGS["rsi_early_min"] <= rsi_now <= SETTINGS["rsi_early_max"] and rsi_now > rsi_prev:
        score += 1
        reasons.append(f"RSI {rsi_now:.0f} (erken, yukseliyor)")

    lookback = SETTINGS["ema_cross_lookback"]
    crossed_recently = False
    for i in range(1, lookback + 1):
        if len(ema_fast) <= i:
            break
        prev_diff = ema_fast.iloc[-i - 1] - ema_slow.iloc[-i - 1]
        curr_diff = ema_fast.iloc[-i] - ema_slow.iloc[-i]
        if prev_diff <= 0 and curr_diff > 0:
            crossed_recently = True
            break
    if crossed_recently:
        score += 1
        reasons.append(f"EMA{SETTINGS['ema_fast']}/{SETTINGS['ema_slow']} yeni kesisim")

    percentile_threshold = np.nanpercentile(bb_width.dropna(), SETTINGS["bb_squeeze_percentile"])
    was_squeezed = bb_width.iloc[-6:-1].min() <= percentile_threshold
    expanding_now = bb_width.iloc[-1] > bb_width.iloc[-2]
    if was_squeezed and expanding_now:
        score += 1
        reasons.append("Bollinger sikisma sonrasi genisliyor")

    lb = SETTINGS["breakout_lookback"]
    prior_high = close.iloc[-lb - 1:-1].max()
    current_price = close.iloc[-1]
    if current_price > prior_high and (current_price / prior_high - 1) < 0.03:
        score += 1
        reasons.append(f"{lb}-mum tepesini yeni kirdi (+%{(current_price/prior_high-1)*100:.1f})")

    if score >= SETTINGS["min_score_to_report"]:
        return {"symbol": symbol, "score": score, "price": current_price, "rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 2), "reasons": reasons}
    return None


def scan_once():
    symbols = get_candidate_symbols()
    log.info(f"{len(symbols)} sembol taraniyor...")
    hits = []
    for symbol in symbols:
        df = get_klines(symbol)
        if df is None:
            continue
        result = analyze(symbol, df)
        if result:
            hits.append(result)
        time.sleep(0.05)

    hits.sort(key=lambda x: x["score"], reverse=True)
    if not hits:
        log.info("Bu turda erken momentum sinyali bulunamadi.")
        return []

    log.info(f"{len(hits)} aday bulundu:")
    for h in hits:
        log.info(f"  {h['symbol']:<14} skor={h['score']}/5  fiyat={h['price']}  RSI={h['rsi']}  hacim=x{h['vol_ratio']}  | {', '.join(h['reasons'])}")
        maybe_alert(h)
    return hits


def run_loop():
    log.info("Erken momentum tarayici baslatildi (sadece izleme, emir vermez).")
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        send_telegram_alert("✅ Erken momentum tarayici baslatildi. Sinyaller buraya dusecek.")
    while True:
        try:
            scan_once()
        except Exception as e:
            log.error(f"Tarama hatasi: {e}")
        time.sleep(SETTINGS["scan_interval_sec"])


if __name__ == "__main__":
    run_loop()
