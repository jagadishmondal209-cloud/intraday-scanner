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
st.set_page_config(page_title="Nifty 50 Intraday 5m + 1m Retest Scanner", page_icon="⚡", layout="wide")
IST = pytz.timezone('Asia/Kolkata')

st.title("⚡ Nifty 50 Intraday AI Scanner (5m Breakout + 1m EMA 9 Retest)")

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
# 2. MACRO, VIX & NIFTY 50 FAKE-CHECK FILTER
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

        vix_chg = get_pct_change("^INDIAVIX")
        metrics["VIX_Chg"] = vix_chg
        if vix_chg < 0:
            bull_points += 1
        elif vix_chg > 2.0:
            bear_points += 1

        crude_chg = get_pct_change("CL=F")
        metrics["Crude_Chg"] = crude_chg
        if crude_chg < 0:
            bull_points += 1
        elif crude_chg > 1.2:
            bear_points += 1

        inr_chg = get_pct_change("INR=X")
        metrics["INR_Chg"] = inr_chg
        if inr_chg < 0:
            bull_points += 1
        elif inr_chg > 0.25:
            bear_points += 1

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
# ==========================================
# 3. OPTION CHAIN CHECKER & ADVANCED INDICATORS (VWAP + RSI)
# ==========================================
def check_nse_option_chain(symbol_clean, direction):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://nseindia.com"
        }
        session = requests.Session()
        session.get("https://nseindia.com", headers=headers, timeout=4)
        url = "https://nseindia.com" + symbol_clean
        resp = session.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            tot_pe_oi = data['filtered']['PE']['totOI']
            tot_ce_oi = data['filtered']['CE']['totOI']
            pcr = tot_pe_oi / tot_ce_oi if tot_ce_oi > 0 else 1.0
            if direction == "BUY":
                return pcr >= 0.90
            elif direction == "SELL":
                return pcr <= 1.10
    except Exception:
        return True
    return True

def calculate_indicators(df):
    df = df.copy()
    df['EMA_9'] = df['Close'].ewm(span=9, adjust=False).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['VOL_MA20'] = df['Volume'].rolling(20).mean()

    # Intraday VWAP Calculation (Reset daily)
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
    df['Date_Only'] = df.index.date
    df['Cum_Vol'] = df.groupby('Date_Only')['Volume'].cumsum()
    df['Cum_TP_Vol'] = (typical_price * df['Volume']).groupby(df['Date_Only']).cumsum()
    df['VWAP'] = df['Cum_TP_Vol'] / df['Cum_Vol'].replace(0, np.nan)

    # RSI (14) for Momentum Confirmation
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # OBV & OBV 20 EMA
    direction = np.sign(df['Close'].diff()).fillna(0)
    df['OBV'] = (direction * df['Volume']).cumsum()
    df['OBV_EMA20'] = df['OBV'].ewm(span=20, adjust=False).mean()

    # Chaikin Money Flow (CMF 20)
    mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mf_volume = mf_multiplier.fillna(0) * df['Volume']
    df['CMF_20'] = mf_volume.rolling(20).sum() / df['Volume'].rolling(20).sum()
    return df
# ==========================================
# 4. 5-MINUTE CHART BREAKOUT & FAKE TRAP FILTER
# ==========================================
def check_5m_setup(df_5m, allow_buy, allow_sell):
    if len(df_5m) < 205:
        return None, None

    df_5m = calculate_indicators(df_5m)
    for offset in range(2, 5):
        c = df_5m.iloc[-offset]
        prev = df_5m.iloc[-(offset + 1)]
        body = abs(c['Close'] - c['Open'])
        if body == 0:
            continue

        vol_ok = c['Volume'] >= (c['VOL_MA20'] * 1.5)

        # 5m BUY Breakout (Solid green candle, small upper wick, 1.5x+ volume, above 200 EMA)
        upper_wick = c['High'] - c['Close']
        is_solid_green = (c['Close'] > c['Open']) and (upper_wick <= body * 0.45)
        crossed_up = (prev['Close'] <= prev['EMA_200'] and c['Close'] > c['EMA_200']) or (c['Close'] > df_5m['High'].iloc[-(offset + 6):-offset].max())

        if allow_buy and is_solid_green and vol_ok and crossed_up:
            if c['Close'] > c['EMA_200'] and c['OBV'] > c['OBV_EMA20'] and c['CMF_20'] > 0:
                return "BUY", round(float(c['Close']), 2)

        # 5m SELL Breakdown (Solid red candle, small lower wick, 1.5x+ volume, below 200 EMA)
        lower_wick = c['Close'] - c['Low']
        is_solid_red = (c['Close'] < c['Open']) and (lower_wick <= body * 0.45)
        crossed_down = (prev['Close'] >= prev['EMA_200'] and c['Close'] < c['EMA_200']) or (c['Close'] < df_5m['Low'].iloc[-(offset + 6):-offset].min())

        if allow_sell and is_solid_red and vol_ok and crossed_down:
            if c['Close'] < c['EMA_200'] and c['OBV'] < c['OBV_EMA20'] and c['CMF_20'] < 0:
                return "SELL", round(float(c['Close']), 2)

    return None, None
# ==========================================
# 5. 1-MINUTE RETEST ENTRY WITH EXACT SL & TARGET
# ==========================================
def check_1m_retest_entry(df_1m, direction, breakout_level):
    if len(df_1m) < 205:
        return False, None, None, None

    df_1m = calculate_indicators(df_1m)
    live_tick = df_1m.iloc[-1]
    curr = df_1m.iloc[-2]
    pullback = df_1m.iloc[-3]

    if direction == "BUY":
        trend_strong = (curr['Close'] > curr['VWAP']) and (curr['Close'] > curr['EMA_200']) and (curr['RSI_14'] >= 55)
        touched_support = (pullback['Low'] <= pullback['EMA_9'] * 1.0015) or (curr['Low'] <= curr['EMA_9'] * 1.0015)
        held_support = (curr['Close'] > curr['EMA_9']) and (curr['Close'] >= breakout_level * 0.9985)
        strong_reversal = (curr['Close'] > curr['Open']) and (curr['Close'] > pullback['High'])

        if trend_strong and touched_support and held_support and strong_reversal:
            entry_price = float(curr['Close'])
            swing_low = min(float(pullback['Low']), float(curr['Low']), float(curr['EMA_9']))
            sl_price = round(swing_low * 0.9992, 2)
            risk = max(entry_price - sl_price, entry_price * 0.0025) # Minimum 0.25% safe risk buffer
            sl_price = round(entry_price - risk, 2)
            target_price = round(entry_price + (risk * 2.0), 2)
            return True, live_tick, sl_price, target_price

    elif direction == "SELL":
        trend_weak = (curr['Close'] < curr['VWAP']) and (curr['Close'] < curr['EMA_200']) and (curr['RSI_14'] <= 45)
        touched_resistance = (pullback['High'] >= pullback['EMA_9'] * 0.9985) or (curr['High'] >= curr['EMA_9'] * 0.9985)
        held_resistance = (curr['Close'] < curr['EMA_9']) and (curr['Close'] <= breakout_level * 1.0015)
        strong_reversal = (curr['Close'] < curr['Open']) and (curr['Close'] < pullback['Low'])

        if trend_weak and touched_resistance and held_resistance and strong_reversal:
            entry_price = float(curr['Close'])
            swing_high = max(float(pullback['High']), float(curr['High']), float(curr['EMA_9']))
            sl_price = round(swing_high * 1.0008, 2)
            risk = max(sl_price - entry_price, entry_price * 0.0025)
            sl_price = round(entry_price + risk, 2)
            target_price = round(entry_price - (risk * 2.0), 2)
            return True, live_tick, sl_price, target_price

    return False, live_tick, None, None
# ==========================================
# 6. AUTO HIGH-MOVEMENT FILTER + FAST BATCH SCANNER
# ==========================================
def is_high_movement_stock(df_5m):
    today_date = df_5m.index[-1].date()
    today_df = df_5m[df_5m.index.date == today_date]
    if len(today_df) < 3:
        return False, 0.0

    day_high = float(today_df['High'].max())
    day_low = float(today_df['Low'].min())
    if day_low == 0:
        return False, 0.0

    day_range_pct = round(((day_high - day_low) / day_low) * 100, 2)
    recent_vol = float(today_df['Volume'].tail(3).mean())
    avg_vol = float(df_5m['Volume'].tail(50).mean())
    vol_active = recent_vol >= (avg_vol * 0.9)

    return (day_range_pct >= 1.0 and vol_active), day_range_pct

def scan_all_nifty50_batch(symbols, allow_buy, allow_sell):
    new_signals = []
    latest_candles = {}
    active_watchlist = []

    try:
        raw_5m = yf.download(symbols, period="5d", interval="5m", group_by="ticker", progress=False, threads=True)
        raw_1m = yf.download(symbols, period="2d", interval="1m", group_by="ticker", progress=False, threads=True)
    except Exception:
        return new_signals, latest_candles, active_watchlist

    for symbol in symbols:
        clean_sym = symbol.replace(".NS", "")
        try:
            df_5m = raw_5m[symbol].dropna(subset=['Close'])
            df_1m = raw_1m[symbol].dropna(subset=['Close'])
            if df_5m.empty or df_1m.empty:
                continue

            df_1m_ind = calculate_indicators(df_1m)
            live_tick = df_1m_ind.iloc[-1]
            latest_candles[clean_sym] = live_tick

            high_move, day_range_pct = is_high_movement_stock(df_5m)
            if not high_move:
                continue

            active_watchlist.append({
                "Stock": clean_sym,
                "Current Price": round(float(live_tick['Close']), 2),
                "Day Move %": day_range_pct
            })

            direction, breakout_level = check_5m_setup(df_5m, allow_buy, allow_sell)
            if direction is None:
                continue

            entry_confirmed, _, sl_price, target_price = check_1m_retest_entry(df_1m, direction, breakout_level)
            if entry_confirmed and check_nse_option_chain(clean_sym, direction):
                closed_1m = df_1m_ind.iloc[-2]
                sig_price = round(float(closed_1m['Close']), 2)
                curr_price = round(float(live_tick['Close']), 2)

                candle_ts = closed_1m.name
                if candle_ts.tzinfo is None:
                    candle_ts = candle_ts.tz_localize('UTC').tz_convert(IST)
                else:
                    candle_ts = candle_ts.tz_convert(IST)

                pct_chg = round(((curr_price - sig_price) / sig_price) * 100, 2) if direction == "BUY" else round(((sig_price - curr_price) / sig_price) * 100, 2)

                new_signals.append({
                    "Stock": clean_sym,
                    "Signal": direction,
                    "Day Move %": day_range_pct,
                    "Signal Time": candle_ts.strftime("%I:%M %p"),
                    "Signal Price": sig_price,
                    "Current Price": curr_price,
                    "Stop Loss": sl_price,
                    "Target": target_price,
                    "Trailing SL": sl_price,
                    "Trailing Target": target_price,
                    "Change %": pct_chg
                })
        except Exception:
            continue

    active_watchlist = sorted(active_watchlist, key=lambda x: x["Day Move %"], reverse=True)
    return new_signals, latest_candles, active_watchlist
# ==========================================
# 7. CONTINUOUS TRAILING SL/TARGET & EXIT MANAGER
# ==========================================
def update_entry_and_exit_lists(latest_candles_map, now_ist):
    updated_entries = []

    for item in st.session_state.entry_list:
        sym = item["Stock"]
        sig_type = item["Signal"]
        entry_price = float(item["Signal Price"])

        # Ensure backward compatibility if old items exist in session
        init_sl = float(item.get("Stop Loss", round(entry_price * 0.996, 2) if sig_type == "BUY" else round(entry_price * 1.004, 2)))
        init_tgt = float(item.get("Target", round(entry_price * 1.008, 2) if sig_type == "BUY" else round(entry_price * 0.992, 2)))
        trail_sl = float(item.get("Trailing SL", init_sl))
        trail_tgt = float(item.get("Trailing Target", init_tgt))
        risk = abs(entry_price - init_sl)

        if sym in latest_candles_map and latest_candles_map[sym] is not None:
            curr = latest_candles_map[sym]
            curr_price = round(float(curr['Close']), 2)
            ema9_val = float(curr['EMA_9'])
            item["Current Price"] = curr_price

            if sig_type == "BUY":
                pct_chg = round(((curr_price - entry_price) / entry_price) * 100, 2)

                # Continuous Trailing SL (Never moves down; trails using EMA 9 or risk step)
                if curr_price > entry_price:
                    candidate_sl = max(round(curr_price - risk, 2), round(ema9_val * 0.9992, 2))
                    if candidate_sl > trail_sl and candidate_sl < curr_price:
                        trail_sl = candidate_sl

                # Continuous Trailing Target (Extends target upward when price approaches within 20% of target)
                if curr_price >= (trail_tgt - risk * 0.2):
                    trail_tgt = round(curr_price + (risk * 1.5), 2)

                ema_opp = curr['Close'] < curr['EMA_200']
                ind_opp = (curr['OBV'] < curr['OBV_EMA20']) or (curr['CMF_20'] < 0)
                sl_hit = curr_price <= trail_sl

            else:
                pct_chg = round(((entry_price - curr_price) / entry_price) * 100, 2)

                # Continuous Trailing SL for SELL (Never moves up; trails downward)
                if curr_price < entry_price:
                    candidate_sl = min(round(curr_price + risk, 2), round(ema9_val * 1.0008, 2))
                    if candidate_sl < trail_sl and candidate_sl > curr_price:
                        trail_sl = candidate_sl

                # Continuous Trailing Target for SELL
                if curr_price <= (trail_tgt + risk * 0.2):
                    trail_tgt = round(curr_price - (risk * 1.5), 2)

                ema_opp = curr['Close'] > curr['EMA_200']
                ind_opp = (curr['OBV'] > curr['OBV_EMA20']) or (curr['CMF_20'] > 0)
                sl_hit = curr_price >= trail_sl

            item["Stop Loss"] = init_sl
            item["Target"] = init_tgt
            item["Trailing SL"] = trail_sl
            item["Trailing Target"] = trail_tgt
            item["Change %"] = pct_chg

            already_exited = any(ex["Stock"] == sym and ex["Original Signal"] == sig_type for ex in st.session_state.exit_list)
            if ((ema_opp and ind_opp) or sl_hit) and not already_exited:
                exit_reason = "Trailing SL Hit" if sl_hit else "200 EMA + OBV/CMF Reversal"
                st.session_state.exit_list.insert(0, {
                    "Stock": sym,
                    "Original Signal": sig_type,
                    "Entry Price": entry_price,
                    "Exit Price": curr_price,
                    "Final Return %": pct_chg,
                    "Reason": exit_reason,
                    "Exit Time": now_ist.strftime("%I:%M:%S %p")
                })

        updated_entries.append(item)
    st.session_state.entry_list = updated_entries
# ==========================================
# 8. 15-SECOND AUTO-SCANNER & DASHBOARD UI
# ==========================================
if "entry_list" not in st.session_state:
    st.session_state.entry_list = []
if "exit_list" not in st.session_state:
    st.session_state.exit_list = []
if "last_date" not in st.session_state:
    st.session_state.last_date = datetime.now(IST).strftime("%Y-%m-%d")

@st.fragment(run_every="15s")
def run_nifty50_scanner():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")

    if st.session_state.last_date != today_str:
        st.session_state.entry_list = []
        st.session_state.exit_list = []
        st.session_state.last_date = today_str

    current_minutes = now_ist.hour * 60 + now_ist.minute
    market_open = (9 * 60 + 25) <= current_minutes <= (14 * 60 + 30)

    allow_buy, allow_sell, macro = get_global_and_nifty_filter()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Nifty 50", f"{macro['Nifty_Chg']}%")
    c2.metric("India VIX", f"{macro['VIX_Chg']}%")
    c3.metric("Crude Oil", f"{macro['Crude_Chg']}%")
    c4.metric("USD / INR", f"{macro['INR_Chg']}%")
    c5.metric("US 10Y Bond", f"{macro['US10Y_Chg']}%")

    st.caption(f"🕒 Time: {now_ist.strftime('%I:%M:%S %p IST')} | Auto-Scan: Every 15s (9:25 AM - 2:30 PM) | Buy Filter: {'✅ ON' if allow_buy else '🚫 BLOCKED'} | Sell Filter: {'✅ ON' if allow_sell else '🚫 BLOCKED'}")
    st.divider()

    if not market_open:
        st.warning("⏰ স্ক্যানিং সময় এখন বন্ধ (সময়: সকাল ৯:২৫ AM থেকে দুপুর ২:৩০ PM)। নির্ধারিত সময়ে প্রতি ১৫ সেকেন্ডে অটো-স্ক্যানিং এবং Entry/Exit লিস্ট আপডেট হবে।")
        return

    with st.spinner("⚡ Scanning Nifty 50 (High-Movement Filter + 5m Breakout + 1m Retest)..."):
        detected_now, latest_candles, active_watchlist = scan_all_nifty50_batch(NIFTY_50_STOCKS, allow_buy, allow_sell)

    for signal_data in detected_now:
        active_in_entry = any(
            x["Stock"] == signal_data["Stock"] and x["Signal"] == signal_data["Signal"]
            for x in st.session_state.entry_list
        )
        already_exited = any(
            ex["Stock"] == signal_data["Stock"] and ex["Original Signal"] == signal_data["Signal"]
            for ex in st.session_state.exit_list
        )
        if not active_in_entry and not already_exited:
            st.session_state.entry_list.insert(0, signal_data)

    update_entry_and_exit_lists(latest_candles, now_ist)

    with st.expander(f"🔍 Active High-Movement Stocks Under Scan ({len(active_watchlist)} Stocks)", expanded=True):
        if active_watchlist:
            st.dataframe(pd.DataFrame(active_watchlist), use_container_width=True, height=200)
        else:
            st.info("No Nifty 50 stock has crossed the 1.0% intraday movement threshold yet.")

    st.divider()

    st.subheader("🟢 ENTRY LIST (Live Trailing SL & Target)")
    if st.session_state.entry_list:
        df_entry = pd.DataFrame(st.session_state.entry_list)
        desired_cols = [
            "Stock", "Signal", "Signal Time", "Signal Price", "Current Price",
            "Stop Loss", "Target", "Trailing SL", "Trailing Target", "Change %"
        ]
        available_cols = [c for c in desired_cols if c in df_entry.columns]
        st.dataframe(df_entry[available_cols], use_container_width=True)
    else:
        st.info("Scanning active stocks every 15s... Waiting for 5m solid breakout + 1m EMA 9 pullback entry.")

    st.divider()

    st.subheader("🔴 EXIT LIST (Trailing SL Hit or 200 EMA + OBV/CMF Reversal)")
    if st.session_state.exit_list:
        df_exit = pd.DataFrame(st.session_state.exit_list)
        st.dataframe(df_exit, use_container_width=True)
    else:
        st.info("No stocks have triggered the Exit condition yet.")

run_nifty50_scanner()
