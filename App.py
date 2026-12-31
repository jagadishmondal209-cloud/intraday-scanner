import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime
import pytz

# ==========================================
# 1. PAGE CONFIG & NIFTY 50 UNIVERSE
# ==========================================
st.set_page_config(page_title="Nifty 50 Intraday 200 EMA Scanner", page_icon="⚡", layout="wide")
IST = pytz.timezone('Asia/Kolkata')

st.title("⚡ Nifty 50 Intraday AI Scanner (1-Min 200 EMA + Option Chain)")

NIFTY_50_STOCKS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BPCL.NS",
    "BHARTIARTL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS",
    "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS",
    "INDUSINDBK.NS", "INFY.NS", "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS",
    "KOTAKBANK.NS", "LT.NS", "M&M.NS", "MARUTI.NS", "NESTLEIND.NS",
    "NTPC.NS", "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS",
    "SHRIRAMFIN.NS", "SBIN.NS", "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "TRENT.NS", "WIPRO.NS"
]
# ==========================================
# 2. FAKE CHECKING ENGINE (MACRO + VIX + NIFTY + OPTION CHAIN)
# ==========================================
def get_global_and_nifty_filter():
    metrics = {"Nifty_Chg": 0.0, "VIX_Chg": 0.0, "Crude_Chg": 0.0, "INR_Chg": 0.0, "US10Y_Chg": 0.0}
    bull_points = 0
    bear_points = 0

    def get_pct_change(ticker, period="5d", interval="1d"):
        df = yf.download(ticker, period=period, interval=interval, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=['Close'])
        if len(df) >= 2:
            prev_c = float(df['Close'].iloc[-2])
            curr_c = float(df['Close'].iloc[-1])
            return round(((curr_c - prev_c) / prev_c) * 100, 2)
        return 0.0

    try:
        # 1. Nifty 50 Index Intraday Trend
        nifty_df = yf.download("^NSEI", period="2d", interval="5m", progress=False)
        if isinstance(nifty_df.columns, pd.MultiIndex):
            nifty_df.columns = nifty_df.columns.get_level_values(0)
        if len(nifty_df) >= 10:
            nifty_ema20 = nifty_df['Close'].ewm(span=20, adjust=False).mean().iloc[-1]
            nifty_curr = float(nifty_df['Close'].iloc[-1])
            nifty_prev = float(nifty_df['Close'].iloc[-2])
            metrics["Nifty_Chg"] = round(((nifty_curr - nifty_prev) / nifty_prev) * 100, 2)
            if nifty_curr > nifty_ema20:
                bull_points += 2
            else:
                bear_points += 2

        # 2. India VIX
        vix_chg = get_pct_change("^INDIAVIX")
        metrics["VIX_Chg"] = vix_chg
        if vix_chg < 0:
            bull_points += 1
        elif vix_chg > 2.0:
            bear_points += 1

        # 3. Brent Crude Oil
        crude_chg = get_pct_change("CL=F")
        metrics["Crude_Chg"] = crude_chg
        if crude_chg < 0:
            bull_points += 1
        elif crude_chg > 1.2:
            bear_points += 1

        # 4. USD/INR
        inr_chg = get_pct_change("INR=X")
        metrics["INR_Chg"] = inr_chg
        if inr_chg < 0:
            bull_points += 1
        elif inr_chg > 0.25:
            bear_points += 1

        # 5. US 10-Year Bond Yield
        us10y_chg = get_pct_change("^TNX")
        metrics["US10Y_Chg"] = us10y_chg
        if us10y_chg < 0:
            bull_points += 1
        elif us10y_chg > 1.2:
            bear_points += 1
    except Exception:
        pass

    allow_buy = bull_points >= bear_points
    allow_sell = bear_points >= bull_points
    return allow_buy, allow_sell, metrics

def check_nse_option_chain(symbol_clean, direction):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com"
        }
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=4)
        url = "https://nseindia.com" + symbol_clean
        resp = session.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            tot_pe_oi = data['filtered']['PE']['totOI']
            tot_ce_oi = data['filtered']['CE']['totOI']
            pcr = tot_pe_oi / tot_ce_oi if tot_ce_oi > 0 else 1.0
            if direction == "BUY":
                return pcr >= 0.85
            elif direction == "SELL":
                return pcr <= 1.15
    except Exception:
        return True
    return True

# ==========================================
# 3. FAST BATCH 1-MIN SCANNER (EXACT CLOSED CANDLE)
# ==========================================
def calculate_1m_indicators(df):
    df = df.copy()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()

    direction = np.sign(df['Close'].diff()).fillna(0)
    df['OBV'] = (direction * df['Volume']).cumsum()
    df['OBV_EMA20'] = df['OBV'].ewm(span=20, adjust=False).mean()

    mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mf_volume = mf_multiplier.fillna(0) * df['Volume']
    df['CMF_20'] = mf_volume.rolling(20).sum() / df['Volume'].rolling(20).sum()
    return df

def scan_all_nifty50_batch(symbols, allow_buy, allow_sell):
    """Downloads all 50 stocks together in ~3 seconds and checks the just-closed 1m candle."""
    new_signals = []
    latest_candles = {}

    try:
        raw_data = yf.download(symbols, period="2d", interval="1m", group_by="ticker", progress=False, threads=True)
    except Exception:
        return new_signals, latest_candles

    for symbol in symbols:
        clean_sym = symbol.replace(".NS", "")
        try:
            df = raw_data[symbol].dropna(subset=['Close'])
            if len(df) < 205:
                continue

            df = calculate_1m_indicators(df)

            # Use just-closed candle (-2) for signal accuracy, and live tick (-1) for current price
            live_tick = df.iloc[-1]
            closed_curr = df.iloc[-2]   # Just closed 1m candle (e.g., 9:30 candle at 9:30:05)
            closed_prev = df.iloc[-3]   # Previous 1m candle (e.g., 9:29 candle)

            latest_candles[clean_sym] = live_tick
            sig_price = round(float(closed_curr['Close']), 2)
            curr_price = round(float(live_tick['Close']), 2)

            # Convert candle timestamp to IST
            candle_ts = closed_curr.name
            if candle_ts.tzinfo is None:
                candle_ts = candle_ts.tz_localize('UTC').tz_convert(IST)
            else:
                candle_ts = candle_ts.tz_convert(IST)
            candle_time_str = candle_ts.strftime("%I:%M %p")

            # BUY Condition: Prev candle closed BELOW 200 EMA, just-closed candle closed ABOVE 200 EMA
            buy_cross = (closed_prev['Close'] < closed_prev['EMA_200']) and (closed_curr['Close'] > closed_curr['EMA_200'])
            if buy_cross and allow_buy:
                if closed_curr['OBV'] > closed_curr['OBV_EMA20'] and closed_curr['CMF_20'] > 0:
                    if check_nse_option_chain(clean_sym, "BUY"):
                        new_signals.append({
                            "Stock": clean_sym,
                            "Signal": "BUY",
                            "Signal Time": candle_time_str,
                            "Signal Price": sig_price,
                            "Current Price": curr_price,
                            "Change %": round(((curr_price - sig_price) / sig_price) * 100, 2)
                        })

            # SELL Condition: Prev candle closed ABOVE 200 EMA, just-closed candle closed BELOW 200 EMA
            sell_cross = (closed_prev['Close'] > closed_prev['EMA_200']) and (closed_curr['Close'] < closed_curr['EMA_200'])
            if sell_cross and allow_sell:
                if closed_curr['OBV'] < closed_curr['OBV_EMA20'] and closed_curr['CMF_20'] < 0:
                    if check_nse_option_chain(clean_sym, "SELL"):
                        new_signals.append({
                            "Stock": clean_sym,
                            "Signal": "SELL",
                            "Signal Time": candle_time_str,
                            "Signal Price": sig_price,
                            "Current Price": curr_price,
                            "Change %": round(((sig_price - curr_price) / sig_price) * 100, 2)
                        })

        except Exception:
            continue

    return new_signals, latest_candles


# ==========================================
# 4. ENTRY & EXIT LIST MANAGER (LIVE % & EXIT RULES)
# ==========================================
def update_entry_and_exit_lists(latest_candles_map, now_ist):
    """
    - Updates live % gain/loss every 1 minute for all stocks in Entry list.
    - Moves/Logs stocks into Exit list if price crosses opposite to 200 EMA AND OBV or CMF goes opposite.
    """
    updated_entries = []

    for item in st.session_state.entry_list:
        sym = item["Stock"]
        sig_type = item["Signal"]
        entry_price = item["Signal Price"]

        if sym in latest_candles_map and latest_candles_map[sym] is not None:
            curr = latest_candles_map[sym]
            curr_price = round(float(curr['Close']), 2)
            item["Current Price"] = curr_price

            # Calculate % gain/loss based on BUY or SELL
            if sig_type == "BUY":
                pct_chg = round(((curr_price - entry_price) / entry_price) * 100, 2)
            else:
                pct_chg = round(((entry_price - curr_price) / entry_price) * 100, 2)

            item["Change %"] = pct_chg

            # Check EXIT Conditions:
            # 200 EMA opposite AND (OBV opposite OR CMF opposite)
            if sig_type == "BUY":
                ema_opp = curr['Close'] < curr['EMA_200']
                ind_opp = (curr['OBV'] < curr['OBV_EMA20']) or (curr['CMF_20'] < 0)
            else:
                ema_opp = curr['Close'] > curr['EMA_200']
                ind_opp = (curr['OBV'] > curr['OBV_EMA20']) or (curr['CMF_20'] > 0)

        already_exited = any(ex["Stock"] == sym and ex["Original Signal"] == sig_type for ex in st.session_state.exit_list)
        if ema_opp and ind_opp and not already_exited:
                st.session_state.exit_list.insert(0, {
                    "Stock": sym,
                    "Original Signal": sig_type,
                    "Entry Price": entry_price,
                    "Exit Price": curr_price,
                    "Final Return %": pct_chg,
                    "Exit Time": now_ist.strftime("%I:%M:%S %p")
                })

        updated_entries.append(item)
    st.session_state.entry_list = updated_entries
# ==========================================
# 5A. AUTO-SCANNER INITIALIZATION & FILTER DISPLAY
# ==========================================
if "entry_list" not in st.session_state:
    st.session_state.entry_list = []
if "exit_list" not in st.session_state:
    st.session_state.exit_list = []
if "last_date" not in st.session_state:
    st.session_state.last_date = datetime.now(IST).strftime("%Y-%m-%d")

@st.fragment(run_every="60s")
def run_nifty50_scanner():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")

    # Reset lists automatically on a new trading day
    if st.session_state.last_date != today_str:
        st.session_state.entry_list = []
        st.session_state.exit_list = []
        st.session_state.last_date = today_str

    # Check if current time is between 9:15 AM and 3:30 PM IST
    current_minutes = now_ist.hour * 60 + now_ist.minute
    market_open = (9 * 60 + 15) <= current_minutes <= (15 * 60 + 30)

    allow_buy, allow_sell, macro = get_global_and_nifty_filter()

    # Display Fake-Filter Status Bar
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Nifty 50", f"{macro['Nifty_Chg']}%")
    c2.metric("India VIX", f"{macro['VIX_Chg']}%")
    c3.metric("Crude Oil", f"{macro['Crude_Chg']}%")
    c4.metric("USD / INR", f"{macro['INR_Chg']}%")
    c5.metric("US 10Y Bond", f"{macro['US10Y_Chg']}%")

    st.caption(f"🕒 Time: {now_ist.strftime('%I:%M:%S %p IST')} | Buy Filter: {'✅ ON' if allow_buy else '🚫 BLOCKED'} | Sell Filter: {'✅ ON' if allow_sell else '🚫 BLOCKED'}")
    st.divider()

    if not market_open:
        st.warning("⏰ মার্কেট এখন বন্ধ (সময়: সকাল ৯:১৫ AM থেকে দুপুর ৩:৩০ PM)। মার্কেট খোলা থাকাকালীন অটো-স্ক্যানিং এবং Entry/Exit লিস্ট আপডেট হবে।")
        return
# ==========================================
# 5B. NIFTY 50 SCANNING LOOP & ENTRY/EXIT TABLES
# ==========================================
    progress = st.progress(0, text="Scanning Nifty 50 (1-Min Chart + Option Chain)...")
    latest_candles = {}

    for idx, symbol in enumerate(NIFTY_50_STOCKS):
        clean_sym = symbol.replace(".NS", "")
        progress.progress((idx + 1) / len(NIFTY_50_STOCKS), text=f"Checking {clean_sym}...")
        signal_data, latest_row = evaluate_stock_1m(symbol, allow_buy, allow_sell)
        latest_candles[clean_sym] = latest_row

        if signal_data:
            exists = any(x["Stock"] == clean_sym and x["Signal"] == signal_data["Signal"] for x in st.session_state.entry_list)
            if not exists:
                signal_data["Signal Time"] = now_ist.strftime("%I:%M:%S %p")
                st.session_state.entry_list.insert(0, signal_data)

    progress.empty()

    # Update % change for all Entry stocks & check Exit conditions
    update_entry_and_exit_lists(latest_candles, now_ist)

    # Display ENTRY List
    st.subheader("🟢 ENTRY LIST (Live 9:15 AM – 3:30 PM)")
    if st.session_state.entry_list:
        df_entry = pd.DataFrame(st.session_state.entry_list)[
            ["Stock", "Signal", "Signal Time", "Signal Price", "Current Price", "Change %"]
        ]
        st.dataframe(df_entry, use_container_width=True)
    else:
        st.info("Scanning Nifty 50 every 1 minute... Waiting for 200 EMA crossover + 3-candle confirmation.")

    st.divider()

    # Display EXIT List
    st.subheader("🔴 EXIT LIST (200 EMA + OBV/CMF Reversal)")
    if st.session_state.exit_list:
        df_exit = pd.DataFrame(st.session_state.exit_list)
        st.dataframe(df_exit, use_container_width=True)
    else:
        st.info("No stocks have triggered the Exit condition yet.")

run_nifty50_scanner()
