import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime
import pytz

# ==========================================
# 1. PAGE CONFIG & TOP 75 HIGH-MOMENTUM F&O (OPTION) STOCKS
# ==========================================
st.set_page_config(page_title="Pro 90%+ Intraday F&O Momentum Scanner", page_icon="🚀", layout="wide")
IST = pytz.timezone('Asia/Kolkata')

st.title("🚀 Pro 90%+ Intraday High-Momentum Option Stocks Scanner")

# Top 75 High-Beta, High-Liquidity NSE F&O (Option) Stocks
HIGH_MOMENTUM_STOCKS = [
    # Nifty 50 High-Momentum Movers
    "RELIANCE.NS", "ICICIBANK.NS", "AXISBANK.NS", "SBIN.NS", "HDFCBANK.NS",
    "INDUSINDBK.NS", "KOTAKBANK.NS", "INFY.NS", "TCS.NS", "HCLTECH.NS",
    "TECHM.NS", "WIPRO.NS", "TATAMOTORS.NS", "M&M.NS", "BAJAJ-AUTO.NS",
    "EICHERMOT.NS", "MARUTI.NS", "TATASTEEL.NS", "HINDALCO.NS", "JSWSTEEL.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "SHRIRAMFIN.NS", "JIOFIN.NS", "BEL.NS",
    "TRENT.NS", "ADANIENT.NS", "ADANIPORTS.NS", "LT.NS", "NTPC.NS",
    "ONGC.NS", "COALINDIA.NS", "BPCL.NS", "SUNPHARMA.NS", "TITAN.NS",

    # High-Beta Nifty Next 50 & Midcap F&O (Option) Movers
    "HAL.NS", "MAZDOCK.NS", "BHEL.NS", "PFC.NS", "RECLTD.NS",
    "IRCTC.NS", "RVNL.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS",
    "FEDERALBNK.NS", "IDFCFIRSTB.NS", "CHOLAFIN.NS", "MUTHOOTFIN.NS", "MANAPPURAM.NS",
    "LICHSGFIN.NS", "DIXON.NS", "POLYCAB.NS", "HAVELLS.NS", "VOLTAS.NS",
    "PERSISTENT.NS", "COFORGE.NS", "LTIM.NS", "MPHASIS.NS", "KPITTECH.NS",
    "DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "LODHA.NS", "ETERNAL.NS",
    "VEDL.NS", "NMDC.NS", "NATIONALUM.NS", "SAIL.NS", "JINDALSTEL.NS",
    "TATAPOWER.NS", "CESC.NS", "TVSMOTOR.NS", "ASHOKLEY.NS", "CUMMINSIND.NS"
]

# ==========================================
# 2. MACRO (CRUDE + DXY + USDINR + BOND + VIX) & NIFTY 50 FILTER
# ==========================================
def get_global_and_nifty_filter():
    metrics = {"Nifty_Chg": 0.0, "VIX_Chg": 0.0, "Crude_Chg": 0.0, "DXY_Chg": 0.0, "INR_Chg": 0.0, "US10Y_Chg": 0.0}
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
            nifty_ema21 = nifty_df['Close'].ewm(span=21, adjust=False).mean().iloc[-1]
            nifty_curr = float(nifty_df['Close'].iloc[-1])
            nifty_prev = float(nifty_df['Close'].iloc[-2])
            metrics["Nifty_Chg"] = round(((nifty_curr - nifty_prev) / nifty_prev) * 100, 2)
            if nifty_curr > nifty_ema21:
                bull_points += 2
            else:
                bear_points += 2

        vix_chg = get_pct_change("^INDIAVIX")
        metrics["VIX_Chg"] = vix_chg
        if vix_chg < 0: bull_points += 1
        elif vix_chg > 2.0: bear_points += 1

        crude_chg = get_pct_change("CL=F")
        metrics["Crude_Chg"] = crude_chg
        if crude_chg < 0: bull_points += 1
        elif crude_chg > 1.2: bear_points += 1

        dxy_chg = get_pct_change("DX-Y.NYB")
        metrics["DXY_Chg"] = dxy_chg
        if dxy_chg < 0: bull_points += 1
        elif dxy_chg > 0.3: bear_points += 1

        inr_chg = get_pct_change("INR=X")
        metrics["INR_Chg"] = inr_chg
        if inr_chg < 0: bull_points += 1
        elif inr_chg > 0.25: bear_points += 1

        us10y_chg = get_pct_change("^TNX")
        metrics["US10Y_Chg"] = us10y_chg
        if us10y_chg < 0: bull_points += 1
        elif us10y_chg > 1.2: bear_points += 1
    except Exception:
        pass

    allow_buy = bull_points >= bear_points
    allow_sell = bear_points >= bull_points
    return allow_buy, allow_sell, metrics
# ==========================================
# 3. OPTION CHAIN PCR & PRO INDICATORS (ADX + VWAP + RSI + EMAs)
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
                return pcr >= 1.05, round(pcr, 2)
            elif direction == "SELL":
                return pcr <= 0.95, round(pcr, 2)
    except Exception:
        return True, 1.0
    return True, 1.0

def calculate_indicators(df):
    df = df.copy()
    df['EMA_5'] = df['Close'].ewm(span=5, adjust=False).mean()
    df['EMA_9'] = df['Close'].ewm(span=9, adjust=False).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_21'] = df['Close'].ewm(span=21, adjust=False).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['VOL_MA20'] = df['Volume'].rolling(20).mean()

    # Intraday VWAP
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
    df['Date_Only'] = df.index.date
    df['Cum_Vol'] = df.groupby('Date_Only')['Volume'].cumsum()
    df['Cum_TP_Vol'] = (typical_price * df['Volume']).groupby(df['Date_Only']).cumsum()
    df['VWAP'] = df['Cum_TP_Vol'] / df['Cum_Vol'].replace(0, np.nan)

    # RSI (14)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # ADX (14) Trend Strength Filter (Filters out sideways traps)
    high_diff = df['High'].diff()
    low_diff = -df['Low'].diff()
    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0)
    tr1 = df['High'] - df['Low']
    tr2 = abs(df['High'] - df['Close'].shift(1))
    tr3 = abs(df['Low'] - df['Close'].shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().replace(0, np.nan)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr14)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr14)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    df['ADX_14'] = dx.rolling(14).mean()

    # OBV & OBV 20 EMA
    direction = np.sign(df['Close'].diff()).fillna(0)
    df['OBV'] = (direction * df['Volume']).cumsum()
    df['OBV_EMA20'] = df['OBV'].ewm(span=20, adjust=False).mean()

    # CMF (20)
    mf_multiplier = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mf_volume = mf_multiplier.fillna(0) * df['Volume']
    df['CMF_20'] = mf_volume.rolling(20).sum() / df['Volume'].rolling(20).sum()
    return df
# ==========================================
# 4. 15M TREND + 5M BOX BREAKOUT + 90%+ CONFIDENCE SCORING
# ==========================================
def check_15m_and_5m_setup(df_15m, df_5m, allow_buy, allow_sell):
    if len(df_15m) < 25 or len(df_5m) < 205:
        return None, None, 0

    df_15m = calculate_indicators(df_15m)
    df_5m = calculate_indicators(df_5m)

    c15 = df_15m.iloc[-1]
    trend_15m_bull = (c15['Close'] > c15['EMA_21']) and (c15['Close'] > c15['VWAP'])
    trend_15m_bear = (c15['Close'] < c15['EMA_21']) and (c15['Close'] < c15['VWAP'])

    for offset in range(2, 5):
        c = df_5m.iloc[-offset]
        box_window = df_5m.iloc[-(offset + 5):-offset]
        box_high = float(box_window['High'].max())
        box_low = float(box_window['Low'].min())

        body = abs(c['Close'] - c['Open'])
        if body == 0:
            continue

        vol_ratio = c['Volume'] / max(c['VOL_MA20'], 1)
        adx_strong = c['ADX_14'] >= 22.0

        # BUY Setup
        upper_wick = c['High'] - c['Close']
        is_solid_green = (c['Close'] > c['Open']) and (upper_wick <= body * 0.30)
        box_break_up = (c['Close'] > box_high) and (c['Close'] > c['EMA_20']) and (c['Close'] > c['EMA_200']) and (c['Close'] > c['VWAP'])

        if allow_buy and trend_15m_bull and is_solid_green and vol_ratio >= 1.6 and box_break_up and adx_strong:
            if c['OBV'] > c['OBV_EMA20'] and c['CMF_20'] > 0.05:
                score = 75
                if vol_ratio >= 2.0: score += 8
                if c['ADX_14'] >= 28.0: score += 5
                if c['CMF_20'] >= 0.12: score += 4
                if upper_wick <= body * 0.12: score += 3
                return "BUY", round(box_high, 2), min(score, 96)

        # SELL Setup
        lower_wick = c['Close'] - c['Low']
        is_solid_red = (c['Close'] < c['Open']) and (lower_wick <= body * 0.30)
        box_break_down = (c['Close'] < box_low) and (c['Close'] < c['EMA_20']) and (c['Close'] < c['EMA_200']) and (c['Close'] < c['VWAP'])

        if allow_sell and trend_15m_bear and is_solid_red and vol_ratio >= 1.6 and box_break_down and adx_strong:
            if c['OBV'] < c['OBV_EMA20'] and c['CMF_20'] < -0.05:
                score = 75
                if vol_ratio >= 2.0: score += 8
                if c['ADX_14'] >= 28.0: score += 5
                if c['CMF_20'] <= -0.12: score += 4
                if lower_wick <= body * 0.12: score += 3
                return "SELL", round(box_low, 2), min(score, 96)

    return None, None, 0
# ==========================================
# 5. 1-MINUTE SUPPORT/RESISTANCE SL & OBV/CMF ENTRY CONFIRMATION
# ==========================================
def check_1m_retest_entry(df_1m, direction, box_edge):
    if len(df_1m) < 205:
        return False, None, None, None

    df_1m = calculate_indicators(df_1m)
    live_tick = df_1m.iloc[-1]
    curr = df_1m.iloc[-2]       # Exact 1-minute signal candle (just closed)
    pullback = df_1m.iloc[-3]   # Previous pullback candle

    # Recent 1-minute swing support/resistance zone (last 10 candles)
    recent_1m_window = df_1m.iloc[-12:-1]
    swing_support_1m = float(recent_1m_window['Low'].min())
    swing_resistance_1m = float(recent_1m_window['High'].max())

    if direction == "BUY":
        # Check OBV > 20 EMA and CMF > 0 on the exact 1-minute entry candle as well
        obv_cmf_bull = (curr['OBV'] > curr['OBV_EMA20']) and (curr['CMF_20'] > 0)
        triple_sync_bull = (curr['Close'] > curr['VWAP']) and (curr['Close'] > curr['EMA_200']) and (curr['RSI_14'] >= 56)
        touched_support = (pullback['Low'] <= pullback['EMA_5'] * 1.0012) or (pullback['Low'] <= pullback['EMA_9'] * 1.0012)
        held_support = (curr['Close'] > curr['EMA_5']) and (curr['Close'] >= box_edge * 0.9985)
        strong_reversal = (curr['Close'] > curr['Open']) and (curr['Close'] > pullback['High'])

        if obv_cmf_bull and triple_sync_bull and touched_support and held_support and strong_reversal:
            entry_price = float(curr['Close'])
            support_level = min(swing_support_1m, float(curr['EMA_20']))
            sl_price = round(support_level * 0.9993, 2)
            risk = max(entry_price - sl_price, entry_price * 0.0035)
            sl_price = round(entry_price - risk, 2)
            target_price = round(entry_price + (risk * 2.0), 2)
            return True, live_tick, sl_price, target_price

    elif direction == "SELL":
        # Check OBV < 20 EMA and CMF < 0 on the exact 1-minute entry candle as well
        obv_cmf_bear = (curr['OBV'] < curr['OBV_EMA20']) and (curr['CMF_20'] < 0)
        triple_sync_bear = (curr['Close'] < curr['VWAP']) and (curr['Close'] < curr['EMA_200']) and (curr['RSI_14'] <= 44)
        touched_resistance = (pullback['High'] >= pullback['EMA_5'] * 0.9988) or (pullback['High'] >= pullback['EMA_9'] * 0.9988)
        held_resistance = (curr['Close'] < curr['EMA_5']) and (curr['Close'] <= box_edge * 1.0015)
        strong_reversal = (curr['Close'] < curr['Open']) and (curr['Close'] < pullback['Low'])

        if obv_cmf_bear and triple_sync_bear and touched_resistance and held_resistance and strong_reversal:
            entry_price = float(curr['Close'])
            resistance_level = max(swing_resistance_1m, float(curr['EMA_20']))
            sl_price = round(resistance_level * 1.0007, 2)
            risk = max(sl_price - entry_price, entry_price * 0.0035)
            sl_price = round(entry_price + risk, 2)
            target_price = round(entry_price - (risk * 2.0), 2)
            return True, live_tick, sl_price, target_price

    return False, live_tick, None, None

# ==========================================
# 6. ULTRA-FAST 75 F&O STOCKS SCANNER (90%+ SCORE ONLY)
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
    vol_active = recent_vol >= (avg_vol * 1.1)

    return (day_range_pct >= 1.2 and vol_active), day_range_pct

def scan_all_nifty50_batch(symbols, allow_buy, allow_sell):
    new_signals = []
    latest_candles = {}
    active_watchlist = []

    try:
        # Step 1: Download 5m data first for all 75 F&O stocks to quickly filter active movers
        raw_5m = yf.download(symbols, period="5d", interval="5m", group_by="ticker", progress=False, threads=True)
    except Exception:
        return new_signals, latest_candles, active_watchlist

    qualified_symbols = []
    active_5m_map = {}

    for symbol in symbols:
        clean_sym = symbol.replace(".NS", "")
        try:
            df_5m = raw_5m[symbol].dropna(subset=['Close'])
            if df_5m.empty:
                continue

            high_move, day_range_pct = is_high_movement_stock(df_5m)
            # Also keep stocks already in entry_list so their live price & trailing SL keep updating
            in_entry = any(x["Stock"] == clean_sym for x in st.session_state.entry_list)

            if high_move or in_entry:
                qualified_symbols.append(symbol)
                active_5m_map[symbol] = (df_5m, day_range_pct, high_move)
        except Exception:
            continue

    if not qualified_symbols:
        return new_signals, latest_candles, active_watchlist

    try:
        # Step 2: Download 15m and 1m data ONLY for the active high-movement F&O stocks (Super Fast)
        raw_15m = yf.download(qualified_symbols, period="5d", interval="15m", group_by="ticker", progress=False, threads=True)
        raw_1m = yf.download(qualified_symbols, period="2d", interval="1m", group_by="ticker", progress=False, threads=True)
    except Exception:
        return new_signals, latest_candles, active_watchlist

    for symbol in qualified_symbols:
        clean_sym = symbol.replace(".NS", "")
        try:
            df_5m, day_range_pct, high_move = active_5m_map[symbol]
            df_15m = raw_15m[symbol].dropna(subset=['Close']) if len(qualified_symbols) > 1 else raw_15m.dropna(subset=['Close'])
            df_1m = raw_1m[symbol].dropna(subset=['Close']) if len(qualified_symbols) > 1 else raw_1m.dropna(subset=['Close'])

            if df_15m.empty or df_1m.empty:
                continue

            df_1m_ind = calculate_indicators(df_1m)
            live_tick = df_1m_ind.iloc[-1]
            latest_candles[clean_sym] = live_tick

            if high_move:
                active_watchlist.append({
                    "Stock": clean_sym,
                    "Current Price": round(float(live_tick['Close']), 2),
                    "Day Move %": day_range_pct
                })

            direction, box_edge, app_score = check_15m_and_5m_setup(df_15m, df_5m, allow_buy, allow_sell)
            if direction is None:
                continue

            entry_confirmed, _, sl_price, target_price = check_1m_retest_entry(df_1m, direction, box_edge)
            pcr_ok, pcr_val = check_nse_option_chain(clean_sym, direction)

            if pcr_ok:
                app_score = min(app_score + 5, 98)

            # Strictly 90% and above score filter
            if entry_confirmed and pcr_ok and app_score >= 90:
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
                    "App Score": f"{app_score}%",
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
# 7. SMART TRAILING SL/TARGET & EXIT MANAGER
# ==========================================
def update_entry_and_exit_lists(latest_candles_map, now_ist):
    updated_entries = []

    for item in st.session_state.entry_list:
        sym = item["Stock"]
        sig_type = item["Signal"]
        entry_price = float(item["Signal Price"])

        init_sl = float(item.get("Stop Loss", round(entry_price * 0.995, 2) if sig_type == "BUY" else round(entry_price * 1.005, 2)))
        init_tgt = float(item.get("Target", round(entry_price * 1.01, 2) if sig_type == "BUY" else round(entry_price * 0.99, 2)))
        trail_sl = float(item.get("Trailing SL", init_sl))
        trail_tgt = float(item.get("Trailing Target", init_tgt))
        risk = abs(entry_price - init_sl)

        if sym in latest_candles_map and latest_candles_map[sym] is not None:
            curr = latest_candles_map[sym]
            curr_price = round(float(curr['Close']), 2)
            ema20_val = float(curr['EMA_20'])
            item["Current Price"] = curr_price

            if sig_type == "BUY":
                pct_chg = round(((curr_price - entry_price) / entry_price) * 100, 2)

                # Start trailing SL only after at least +0.4% profit so small noise doesn't hit SL
                if pct_chg >= 0.40:
                    candidate_sl = max(round(entry_price * 1.001, 2), round(ema20_val * 0.9992, 2))
                    if candidate_sl > trail_sl and candidate_sl < curr_price:
                        trail_sl = candidate_sl

                if curr_price >= (trail_tgt - risk * 0.15):
                    trail_tgt = round(curr_price + (risk * 1.5), 2)

                ema_opp = curr['Close'] < curr['EMA_200']
                ind_opp = (curr['OBV'] < curr['OBV_EMA20']) and (curr['CMF_20'] < 0)
                sl_hit = curr_price <= trail_sl

            else:
                pct_chg = round(((entry_price - curr_price) / entry_price) * 100, 2)

                if pct_chg >= 0.40:
                    candidate_sl = min(round(entry_price * 0.999, 2), round(ema20_val * 1.0008, 2))
                    if candidate_sl < trail_sl and candidate_sl > curr_price:
                        trail_sl = candidate_sl

                if curr_price <= (trail_tgt + risk * 0.15):
                    trail_tgt = round(curr_price - (risk * 1.5), 2)

                ema_opp = curr['Close'] > curr['EMA_200']
                ind_opp = (curr['OBV'] > curr['OBV_EMA20']) and (curr['CMF_20'] > 0)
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
# 8. 15-SECOND AUTO-SCANNER & MASTER DASHBOARD UI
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
    market_open = (9 * 60 + 30) <= current_minutes <= (14 * 60 + 30)

    allow_buy, allow_sell, macro = get_global_and_nifty_filter()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Nifty 50", f"{macro['Nifty_Chg']}%")
    c2.metric("India VIX", f"{macro['VIX_Chg']}%")
    c3.metric("Crude Oil", f"{macro['Crude_Chg']}%")
    c4.metric("DXY Index", f"{macro['DXY_Chg']}%")
    c5.metric("USD / INR", f"{macro['INR_Chg']}%")
    c6.metric("US 10Y Bond", f"{macro['US10Y_Chg']}%")

    st.caption(f"🕒 Time: {now_ist.strftime('%I:%M:%S %p IST')} | Triple Sync (15m+5m+1m) | Buy: {'✅ ON' if allow_buy else '🚫 BLOCKED'} | Sell: {'✅ ON' if allow_sell else '🚫 BLOCKED'}")
    st.divider()

    if not market_open:
        st.warning("⏰ স্ক্যানিং সময় এখন বন্ধ (নিরাপদ ট্রেডিং সময়: সকাল ৯:৩০ AM থেকে দুপুর ২:৩০ PM)।")
        return

    with st.spinner("⚡ Scanning High-Momentum Stocks (90%+ Score Filter)..."):
        detected_now, latest_candles, active_watchlist = scan_all_nifty50_batch(HIGH_MOMENTUM_STOCKS, allow_buy, allow_sell)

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
            st.dataframe(pd.DataFrame(active_watchlist), use_container_width=True, height=180)
        else:
            st.info("No Nifty 50 stock has crossed the 1.0% intraday movement threshold yet.")

    st.divider()

    st.subheader("🟢 ENTRY LIST (Triple Sync + App Score >= 90% + Trailing SL/Target)")
    if st.session_state.entry_list:
        df_entry = pd.DataFrame(st.session_state.entry_list)
        desired_cols = [
            "Stock", "Signal", "App Score", "Signal Time", "Signal Price", "Current Price",
            "Stop Loss", "Target", "Trailing SL", "Trailing Target", "Change %"
        ]
        available_cols = [c for c in desired_cols if c in df_entry.columns]
        st.dataframe(df_entry[available_cols], use_container_width=True)
    else:
        st.info("Scanning every 15s... Waiting for 15m Trend + 5m Solid Box Breakout + 1m EMA 5 Pullback.")

    st.divider()

    st.subheader("🔴 EXIT LIST (Trailing SL Hit or Reversal)")
    if st.session_state.exit_list:
        df_exit = pd.DataFrame(st.session_state.exit_list)
        st.dataframe(df_exit, use_container_width=True)
    else:
        st.info("No stocks have triggered the Exit condition yet.")

run_nifty50_scanner()
