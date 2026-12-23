import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import feedparser
from datetime import datetime
import pytz

# ==========================================
# 1. PAGE CONFIG & UI HEADER
# ==========================================
st.set_page_config(page_title="AI Intraday Stock Scanner", page_icon="📈", layout="wide")
IST = pytz.timezone('Asia/Kolkata')

st.title("📈 AI Intraday Institutional Stock Scanner (NSE)")
st.caption(f"Live On-Demand Scanner | Last Checked: {datetime.now(IST).strftime('%d %b %Y, %I:%M %p IST')}")

# High-Liquidity Nifty 500 / FnO Stock Universe
LIQUID_STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS", "TATAMOTORS.NS",
    "NTPC.NS", "POWERGRID.NS", "TITAN.NS", "ULTRACEMCO.NS", "ADANIENT.NS",
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "M&M.NS", "BAJAJFINSV.NS",
    "TECHM.NS", "WIPRO.NS", "HCLTECH.NS", "ONGC.NS", "COALINDIA.NS",
    "BEL.NS", "HAL.NS", "TRENT.NS", "ZOMATO.NS", "DLF.NS",
    "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "INDUSINDBK.NS", "CHOLAFIN.NS",
    "MUTHOOTFIN.NS", "SHRIRAMFIN.NS", "PFC.NS", "RECLTD.NS", "IRCTC.NS",
    "POLYCAB.NS", "DIXON.NS", "PERSISTENT.NS", "COFORGE.NS", "LTIM.NS"
]
# ==========================================
# 2. MACRO & NEWS SENTIMENT ENGINE (FIXED 5D DATA)
# ==========================================
def get_macro_and_news_sentiment():
    macro_score = 0
    details = {'Crude_Oil': 0.0, 'US_10Y_Bond': 0.0, 'USD_INR': 0.0}

    def fetch_change(ticker_symbol):
        df = yf.download(ticker_symbol, period="5d", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=['Close'])
        if len(df) >= 2:
            prev_close = float(df['Close'].iloc[-2])
            curr_close = float(df['Close'].iloc[-1])
            return round(((curr_close - prev_close) / prev_close) * 100, 2)
        return 0.0

    try:
        # 1. Brent Crude Oil (Sharp rise is negative for Indian market)
        crude_chg = fetch_change("BZ=F")
        details['Crude_Oil'] = crude_chg
        if crude_chg < -0.5: macro_score += 1
        elif crude_chg > 1.2: macro_score -= 1

        # 2. US 10-Year Bond Yield (Rising yields cause FII outflow)
        us10y_chg = fetch_change("^TNX")
        details['US_10Y_Bond'] = us10y_chg
        if us10y_chg < -0.5: macro_score += 1
        elif us10y_chg > 1.2: macro_score -= 1

        # 3. USD/INR (Rising USD/INR means Rupee falling -> bearish)
        inr_chg = fetch_change("INR=X")
        details['USD_INR'] = inr_chg
        if inr_chg < -0.1: macro_score += 1
        elif inr_chg > 0.25: macro_score -= 1
    except Exception:
        pass

    # 4. Moneycontrol Business News RSS
    news_score = 0
    positive_words = ["surge", "rally", "profit", "growth", "buy", "upgrade", "bullish", "high", "inflow"]
    negative_words = ["crash", "fall", "slump", "loss", "downgrade", "bearish", "outflow", "inflation", "war"]
    headlines = []

    try:
        feed = feedparser.parse("https://moneycontrol.com")
        for entry in feed.entries[:12]:
            title = entry.title
            headlines.append(title)
            t_low = title.lower()
            if any(w in t_low for w in positive_words): news_score += 1
            if any(w in t_low for w in negative_words): news_score -= 1
    except Exception:
        pass

    details['News_Score'] = news_score
    details['Headlines'] = headlines[:5]
    sentiment = "BULLISH" if (macro_score + news_score) >= 0 else "BEARISH"
    return sentiment, details
# ==========================================
# 3. TECHNICAL INDICATORS & PATTERNS
# ==========================================
def calculate_indicators(df):
    direction = np.sign(df['Close'].diff()).fillna(0)
    df['OBV'] = (direction * df['Volume']).cumsum()
    df['OBV_EMA20'] = df['OBV'].ewm(span=20, adjust=False).mean()

    mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mf_volume = mf_multiplier.fillna(0) * df['Volume']
    df['CMF_20'] = mf_volume.rolling(20).sum() / df['Volume'].rolling(20).sum()
    return df

def detect_w_pattern(df_1m):
    recent = df_1m.tail(20)
    lows = recent['Low'].values
    closes = recent['Close'].values
    if len(lows) < 15:
        return False
    first_bottom = np.min(lows[:8])
    middle_peak = np.max(recent['High'].values[5:14])
    second_bottom = np.min(lows[10:18])
    return abs(second_bottom - first_bottom) / first_bottom <= 0.003 and closes[-1] > middle_peak

def detect_m_pattern(df_1m):
    recent = df_1m.tail(20)
    highs = recent['High'].values
    closes = recent['Close'].values
    if len(highs) < 15:
        return False
    first_top = np.max(highs[:8])
    middle_valley = np.min(recent['Low'].values[5:14])
    second_top = np.max(highs[10:18])
    return abs(second_top - first_top) / first_top <= 0.003 and closes[-1] < middle_valley
# ==========================================
# 4. ON-DEMAND STOCK SCANNER FUNCTION
# ==========================================
def scan_single_stock(symbol, macro_sentiment):
    try:
        df_daily = yf.download(symbol, period="60d", interval="1d", progress=False)
        if df_daily.empty or len(df_daily) < 20:
            return None

        if isinstance(df_daily.columns, pd.MultiIndex):
            df_daily.columns = df_daily.columns.get_level_values(0)

        # Liquidity Check: Average daily turnover > 50 Cr INR
        avg_turnover = (df_daily['Close'].tail(10) * df_daily['Volume'].tail(10)).mean()
        if avg_turnover < 50_00_00_000:
            return None

        df_daily = calculate_indicators(df_daily)
        consolidation_window = df_daily.iloc[-16:-2]
        cons_high = consolidation_window['High'].max()
        cons_low = consolidation_window['Low'].min()
        cons_range_pct = ((cons_high - cons_low) / cons_low) * 100

        yesterday = df_daily.iloc[-2]
        avg_vol_14d = consolidation_window['Volume'].mean()
        obv_diff_pct = abs(yesterday['OBV'] - yesterday['OBV_EMA20']) / abs(yesterday['OBV_EMA20']) * 100

        daily_buy = (
            cons_range_pct <= 8.0 and yesterday['Close'] > cons_high and
            yesterday['Volume'] > (avg_vol_14d * 1.8) and yesterday['OBV'] > yesterday['OBV_EMA20'] and
            obv_diff_pct <= 2.5 and yesterday['CMF_20'] > 0
        )
        daily_sell = (
            cons_range_pct <= 8.0 and yesterday['Close'] < cons_low and
            yesterday['Volume'] > (avg_vol_14d * 1.8) and yesterday['OBV'] < yesterday['OBV_EMA20'] and
            obv_diff_pct <= 2.5 and yesterday['CMF_20'] < 0
        )

        if not (daily_buy or daily_sell):
            return None

        df_5m = yf.download(symbol, period="5d", interval="5m", progress=False)
        df_1m = yf.download(symbol, period="1d", interval="1m", progress=False)

        if df_5m.empty or df_1m.empty:
            return None

        for df in [df_5m, df_1m]:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        df_5m = calculate_indicators(df_5m)
        df_1m = calculate_indicators(df_1m)

        cons_5m = df_5m.iloc[-12:-1]
        high_5m = cons_5m['High'].max()
        low_5m = cons_5m['Low'].min()
        curr_5m = df_5m.iloc[-1]
        avg_vol_5m = cons_5m['Volume'].mean()
        curr_1m = df_1m.iloc[-1]

        # BUY SIGNAL CHECK
        if daily_buy and macro_sentiment == "BULLISH":
            if (curr_5m['Close'] > high_5m and curr_5m['Volume'] > (avg_vol_5m * 2.0) and
                curr_5m['Close'] > curr_5m['Open'] and
                (curr_5m['High'] - curr_5m['Close']) < (curr_5m['Close'] - curr_5m['Open']) * 0.5 and
                curr_5m['OBV'] > curr_5m['OBV_EMA20'] and curr_1m['OBV'] > curr_1m['OBV_EMA20'] and
                detect_w_pattern(df_1m)):
                
                entry = round(float(curr_1m['Close']), 2)
                sl = round(float(low_5m * 0.999), 2)
                target = round(entry + ((entry - sl) * 2.0), 2)
                return {"Stock": symbol.replace(".NS", ""), "Signal": "BUY", "Entry": entry, "Stop Loss": sl, "Target": target}

        # SELL SIGNAL CHECK
        if daily_sell and macro_sentiment == "BEARISH":
            if (curr_5m['Close'] < low_5m and curr_5m['Volume'] > (avg_vol_5m * 2.0) and
                curr_5m['Close'] < curr_5m['Open'] and
                (curr_5m['Close'] - curr_5m['Low']) < (curr_5m['Open'] - curr_5m['Close']) * 0.5 and
                curr_5m['OBV'] < curr_5m['OBV_EMA20'] and curr_1m['OBV'] < curr_1m['OBV_EMA20'] and
                detect_m_pattern(df_1m)):
                
                entry = round(float(curr_1m['Close']), 2)
                sl = round(float(high_5m * 1.001), 2)
                target = round(entry - ((sl - entry) * 2.0), 2)
                return {"Stock": symbol.replace(".NS", ""), "Signal": "SELL", "Entry": entry, "Stop Loss": sl, "Target": target}

    except Exception:
        pass
    return None
# ==========================================
# 5. AUTO-SCANNING ENGINE (NO BUTTON CLICK NEEDED)
# ==========================================
if "detected_signals" not in st.session_state:
    st.session_state.detected_signals = []

@st.fragment(run_every="60s")
def auto_market_scanner():
    now_ist = datetime.now(IST)
    st.info(f"🔄 Auto-Scanner Active | Last Auto-Scan: {now_ist.strftime('%I:%M:%S %p IST')} (Next scan in 60 seconds)")

    sentiment, macro = get_macro_and_news_sentiment()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Market Mood", sentiment)
    col2.metric("Brent Crude Oil", f"{macro.get('Crude_Oil', 0)}%")
    col3.metric("US 10Y Bond Yield", f"{macro.get('US_10Y_Bond', 0)}%")
    col4.metric("USD / INR", f"{macro.get('USD_INR', 0)}%")

    with st.expander("📰 Latest Moneycontrol Business Headlines Checked"):
        for h in macro.get('Headlines', []):
            st.write(f"- {h}")

    st.divider()

    progress_bar = st.progress(0, text="Auto-scanning high-liquidity NSE stocks...")
    new_hits = []

    for idx, stock in enumerate(LIQUID_STOCKS):
        progress_bar.progress((idx + 1) / len(LIQUID_STOCKS), text=f"Scanning {stock.replace('.NS', '')}...")
        res = scan_single_stock(stock, sentiment)
        if res:
            res["Detected Time"] = now_ist.strftime("%I:%M %p")
            new_hits.append(res)

    progress_bar.empty()

    # Save newly detected stocks without duplicating existing ones
    existing_stocks = {(item["Stock"], item["Signal"]) for item in st.session_state.detected_signals}
    for hit in new_hits:
        if (hit["Stock"], hit["Signal"]) not in existing_stocks:
            st.session_state.detected_signals.insert(0, hit)

    if st.session_state.detected_signals:
        st.success(f"🎯 {len(st.session_state.detected_signals)} Stock Signal(s) Detected!")
        st.dataframe(pd.DataFrame(st.session_state.detected_signals), use_container_width=True)
    else:
        st.warning("⏳ অটো-স্ক্যানিং চলছে... এই মুহূর্তে ১০০% শর্ত পূরণ করা কোনো স্টক পাওয়া যায়নি। শর্ত মিললেই এখানে অটোমেটিক চলে আসবে।")

auto_market_scanner()
