"""Live-data tools used by the smart assistant (agent) mode."""
import requests
import yfinance as yf
from ddgs import DDGS

TROY_OUNCE_G = 31.1035


def web_search(query):
    with DDGS() as d:
        rows = list(d.text(query, region="in-en", max_results=5))
    return [{"title": r.get("title"), "snippet": r.get("body"), "url": r.get("href")} for r in rows]


def news_search(query):
    with DDGS() as d:
        rows = list(d.news(query, region="in-en", max_results=5))
    return [{"title": r.get("title"), "snippet": r.get("body"), "source": r.get("source"),
             "date": r.get("date")} for r in rows]


def _last_price(symbol):
    h = yf.Ticker(symbol).history(period="5d")
    if h.empty:
        raise ValueError(f"No data for {symbol}")
    last = float(h["Close"].iloc[-1])
    prev = float(h["Close"].iloc[-2]) if len(h) > 1 else last
    return last, last - prev, (last - prev) / prev * 100 if prev else 0


def stock_price(symbol):
    last, chg, pct = _last_price(symbol)
    cur = ""
    try:
        cur = yf.Ticker(symbol).fast_info.get("currency", "")
    except Exception:
        pass
    return {"symbol": symbol, "price": round(last, 2), "currency": cur,
            "change": round(chg, 2), "change_percent": round(pct, 2)}


def gold_price():
    usd_oz, _, pct = _last_price("GC=F")
    silver_oz, _, _ = _last_price("SI=F")
    inr, _, _ = _last_price("USDINR=X")
    gold_g_inr = usd_oz * inr / TROY_OUNCE_G
    silver_g_inr = silver_oz * inr / TROY_OUNCE_G
    return {
        "gold_usd_per_ounce": round(usd_oz, 2),
        "usd_inr": round(inr, 2),
        "gold_inr_per_gram_24k_international": round(gold_g_inr, 2),
        "gold_inr_per_10g_24k_international": round(gold_g_inr * 10, 2),
        "gold_inr_per_gram_22k_international": round(gold_g_inr * 22 / 24, 2),
        "silver_inr_per_gram_international": round(silver_g_inr, 2),
        "day_change_percent": round(pct, 2),
        "note": "International-parity price. Indian retail rate is higher (import duty + 3% GST + making charges). "
                "For the exact local jeweller rate, also use web_search.",
    }


def currency_convert(amount, from_currency, to_currency):
    f, t = from_currency.upper(), to_currency.upper()
    if f == t:
        return {"result": amount}
    rate, _, _ = _last_price(f"{f}{t}=X")
    return {"rate": round(rate, 4), "amount": amount, "result": round(amount * rate, 2),
            "from": f, "to": t}


def weather(city):
    g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": city, "count": 1}, timeout=10).json()
    if not g.get("results"):
        return {"error": f"City '{city}' not found"}
    p = g["results"][0]
    w = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": p["latitude"], "longitude": p["longitude"],
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto", "forecast_days": 3}, timeout=10).json()
    return {"city": p["name"], "country": p.get("country"), "current": w["current"], "daily": w["daily"]}


def image_search(query):
    """Returns image URLs. The UI displays them as real images (not links)."""
    with DDGS() as d:
        rows = list(d.images(query, region="in-en", safesearch="moderate", max_results=4))
    return [{"url": r.get("image"), "thumb": r.get("thumbnail"), "title": r.get("title")} for r in rows]


FUNCTIONS = {
    "web_search": web_search, "news_search": news_search, "stock_price": stock_price,
    "gold_price": gold_price, "currency_convert": currency_convert,
    "weather": weather, "image_search": image_search,
}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
TOOL_SPECS = [
    _fn("web_search", "Search the web for current information, facts, local prices (e.g. today's gold rate in a city), anything.",
        {"query": S}, ["query"]),
    _fn("news_search", "Get the latest news headlines on a topic.", {"query": S}, ["query"]),
    _fn("stock_price", "Live stock/index/crypto price from Yahoo Finance. Indian NSE stocks end with .NS (e.g. TCS.NS, RELIANCE.NS), "
        "BSE with .BO, Nifty 50 = ^NSEI, Sensex = ^BSESN, Bank Nifty = ^NSEBANK, US stocks plain (AAPL), Bitcoin = BTC-USD.",
        {"symbol": S}, ["symbol"]),
    _fn("gold_price", "Current gold and silver price in INR per gram / 10 grams and USD per ounce.", {}, []),
    _fn("currency_convert", "Convert an amount between currencies using live rates.",
        {"amount": {"type": "number"}, "from_currency": S, "to_currency": S},
        ["amount", "from_currency", "to_currency"]),
    _fn("weather", "Current weather and 3-day forecast for a city.", {"city": S}, ["city"]),
    _fn("image_search", "Find pictures. Use whenever the user asks to see / show an image or photo of something.",
        {"query": S}, ["query"]),
]
