"""Descarga de velas de Bybit e indicadores técnicos. Solo lectura de datos públicos."""
import numpy as np
import pandas as pd
import requests

ATR_STOP_MULT = 2.0


def fetch_candles(symbol: str, interval: str, limit: int, base_url: str, category: str) -> pd.DataFrame:
    """Bybit v5 /market/kline. Devuelve las velas de la más antigua a la más reciente."""
    r = requests.get(
        f"{base_url}/v5/market/kline",
        params={"category": category, "symbol": symbol, "interval": interval, "limit": limit},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("retCode") != 0:
        raise RuntimeError(f"Bybit error {data.get('retCode')}: {data.get('retMsg')}")
    rows = data["result"]["list"][::-1]  # Bybit las entrega de la más nueva a la más vieja
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume", "turnover"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df


def demo_candles(symbol: str, limit: int) -> pd.DataFrame:
    rng = np.random.default_rng(sum(map(ord, symbol)))
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, limit)))
    return pd.DataFrame({
        "open": close,
        "high": close * (1 + rng.uniform(0, 0.005, limit)),
        "low": close * (1 - rng.uniform(0, 0.005, limit)),
        "close": close,
        "volume": rng.uniform(100, 1000, limit),
    })


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def analyze(df: pd.DataFrame, buy_threshold: int = 3, sell_threshold: int = -3) -> dict:
    c = df["close"]
    ema20, ema50, ema200 = ema(c, 20), ema(c, 50), ema(c, 200)
    macd = ema(c, 12) - ema(c, 26)
    macd_sig = ema(macd, 9)
    r = rsi(c)
    mid, std = c.rolling(20).mean(), c.rolling(20).std()
    upper, lower = mid + 2 * std, mid - 2 * std
    vol_ratio = df["volume"].iloc[-1] / df["volume"].rolling(20).mean().iloc[-1]
    a = atr(df).iloc[-1]
    price = c.iloc[-1]

    score, reasons = 0, []

    if ema50.iloc[-1] > ema200.iloc[-1]:
        score += 1; reasons.append("tendencia alcista (EMA50 > EMA200)")
    else:
        score -= 1; reasons.append("tendencia bajista (EMA50 < EMA200)")
    if price > ema20.iloc[-1]:
        score += 1; reasons.append("precio sobre EMA20")
    else:
        score -= 1; reasons.append("precio bajo EMA20")

    if r.iloc[-1] < 30:
        score += 2; reasons.append(f"RSI en sobreventa ({r.iloc[-1]:.0f})")
    elif r.iloc[-1] > 70:
        score -= 2; reasons.append(f"RSI en sobrecompra ({r.iloc[-1]:.0f})")

    if macd.iloc[-2] < macd_sig.iloc[-2] and macd.iloc[-1] > macd_sig.iloc[-1]:
        score += 2; reasons.append("cruce MACD alcista")
    elif macd.iloc[-2] > macd_sig.iloc[-2] and macd.iloc[-1] < macd_sig.iloc[-1]:
        score -= 2; reasons.append("cruce MACD bajista")

    if price <= lower.iloc[-1]:
        score += 1; reasons.append("precio en banda de Bollinger inferior")
    elif price >= upper.iloc[-1]:
        score -= 1; reasons.append("precio en banda de Bollinger superior")

    if vol_ratio > 1.5 and score != 0:
        score += 1 if score > 0 else -1
        reasons.append(f"volumen alto ({vol_ratio:.1f}x la media)")

    signal = "COMPRA" if score >= buy_threshold else "VENTA" if score <= sell_threshold else "ESPERAR"
    stop = price - ATR_STOP_MULT * a if signal == "COMPRA" else price + ATR_STOP_MULT * a
    return {
        "price": round(float(price), 6),
        "score": int(score),
        "signal": signal,
        "rsi": round(float(r.iloc[-1]), 1),
        "stop": round(float(stop), 6) if signal != "ESPERAR" else None,
        "reasons": reasons,
    }
