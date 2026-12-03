"""
API + analizador de mercado cripto (Bybit). SOLO ANÁLISIS Y AVISOS: no opera ni usa claves.

Un hilo en segundo plano analiza cada CHECK_EVERY_SEC segundos, avisa por Telegram
cuando una señal de COMPRA/VENTA cambia, y el frontend lee los resultados por HTTP.
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from analysis import analyze, demo_candles, fetch_candles

# ---------- Configuración por variables de entorno ----------
SYMBOLS = [s.strip().upper() for s in os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT").split(",") if s.strip()]
INTERVAL = os.getenv("INTERVAL", "60")                 # Bybit: 1,5,15,30,60,120,240,D...
CANDLES = int(os.getenv("CANDLES", "300"))             # mínimo ~210 por la EMA200
CHECK_EVERY_SEC = int(os.getenv("CHECK_EVERY_SEC", "900"))
BUY_THRESHOLD = int(os.getenv("BUY_THRESHOLD", "3"))
SELL_THRESHOLD = int(os.getenv("SELL_THRESHOLD", "-3"))
BYBIT_BASE_URL = os.getenv("BYBIT_BASE_URL", "https://api.bybit.com")
BYBIT_CATEGORY = os.getenv("BYBIT_CATEGORY", "spot")   # spot | linear | inverse
NOTIFY_ON_START = os.getenv("NOTIFY_ON_START", "false").lower() == "true"
DEMO = os.getenv("DEMO", "false").lower() == "true"
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

LABELS = {"1": "1m", "5": "5m", "15": "15m", "30": "30m", "60": "1h", "120": "2h",
          "240": "4h", "360": "6h", "720": "12h", "D": "1d", "W": "1sem"}
INTERVAL_LABEL = LABELS.get(INTERVAL, INTERVAL)

# ---------- Estado en memoria ----------
lock = threading.Lock()
signals: dict = {}            # símbolo -> último análisis
last_alerted: dict = {}       # símbolo -> última señal avisada
alerts: list = []             # historial de avisos (máx. 50)
status = {"last_run": None, "last_error": None, "runs": 0}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def notify(text: str) -> None:
    print(text, flush=True)
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        try:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": text},
                timeout=15,
            )
        except requests.RequestException as e:
            print(f"[aviso] Telegram falló: {e}", flush=True)


def run_cycle(first_run: bool) -> None:
    errors = []
    for sym in SYMBOLS:
        try:
            df = demo_candles(sym, CANDLES) if DEMO else fetch_candles(
                sym, INTERVAL, CANDLES, BYBIT_BASE_URL, BYBIT_CATEGORY)
            res = analyze(df, BUY_THRESHOLD, SELL_THRESHOLD)
        except Exception as e:
            errors.append(f"{sym}: {e}")
            continue

        res["symbol"] = sym
        res["updated_at"] = now_iso()
        should_alert = res["signal"] != "ESPERAR" and res["signal"] != last_alerted.get(sym)

        with lock:
            signals[sym] = res
            if should_alert:
                last_alerted[sym] = res["signal"]
                if not first_run or NOTIFY_ON_START:
                    alerts.insert(0, {"symbol": sym, "signal": res["signal"], "price": res["price"],
                                      "stop": res["stop"], "reasons": res["reasons"], "at": res["updated_at"]})
                    del alerts[50:]
        if should_alert and (not first_run or NOTIFY_ON_START):
            icon = "🟢" if res["signal"] == "COMPRA" else "🔴"
            notify(
                f"{icon} {res['signal']} {sym} ({INTERVAL_LABEL})\n"
                f"Precio: {res['price']}\nStop sugerido: {res['stop']}\nPuntuación: {res['score']}\n"
                f"Motivos: {'; '.join(res['reasons'])}\n"
                "Decide tú: este bot no opera."
            )
    with lock:
        status["last_run"] = now_iso()
        status["runs"] += 1
        status["last_error"] = "; ".join(errors) if errors else None


def loop() -> None:
    first = True
    while True:
        try:
            run_cycle(first)
        except Exception as e:  # que el hilo nunca muera
            with lock:
                status["last_error"] = str(e)
        first = False
        time.sleep(CHECK_EVERY_SEC)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=loop, daemon=True).start()
    yield


app = FastAPI(title="Bot de análisis cripto (Bybit)", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/signals")
def get_signals():
    with lock:
        return {
            "interval": INTERVAL_LABEL,
            "demo": DEMO,
            "status": dict(status),
            "signals": [signals[s] for s in SYMBOLS if s in signals],
        }


@app.get("/api/alerts")
def get_alerts():
    with lock:
        return {"alerts": list(alerts)}
