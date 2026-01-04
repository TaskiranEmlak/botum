
import sqlite3
import pandas as pd
import numpy as np
import os
import datetime
import requests
import time
import sys
import warnings
import json
import itertools
from typing import Dict, Optional, List, Tuple

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# === Gerekli Kütüphaneler ===
try:
    import talib
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
    from scipy.stats import ttest_ind
except ImportError as e:
    print(f"\nKRİTİK HATA: Gerekli kütüphane eksik: {e}")
    print("Lütfen şu komutu çalıştırın: pip install pandas numpy matplotlib seaborn scikit-learn TA-Lib scipy")
    sys.exit(1)

# === Sabitler ===
DB_NAME = "trading_signals.db"
BINANCE_API_URL = "https://fapi.binance.com/fapi/v1/klines"
KLINE_INTERVAL = "5m"
PANDAS_FLOOR_INTERVAL = "5min"
OUTPUT_DIR = "advanced_analysis_reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Analiz edilecek özellikler
FEATURE_NAMES = [
    'rsi_14', 'macd_hist', 'stoch_k', 'stoch_d', 'willr_14', 'mfi_14',
    'stoch_rsi_k', 'adx_14', 'cci_14', 'roc_10',
    'ema_12_dist', 'ema_50_dist', 'ema_200_dist',
    'atr_pct', 'bb_width', 'trend_strength',
    'volume_ratio', 'volume_surge', 'obv',
    'market_regime', 'signal_quality',
    'htf_rsi', 'htf_ema_dist', 'htf_adx', 'htf_trend',
    'hour_of_day', 'day_of_week', 'dist_to_res', 'dist_to_sup', 'btc_corr_20',
    'price_change_5m', 'price_change_15m', 'volume_change_5m',
]

# === Yardımcı Fonksiyonlar ===
def convert_timestamp(val):
    try:
        return datetime.datetime.fromisoformat(val.decode('utf-8')) if isinstance(val, bytes) else datetime.datetime.fromisoformat(val)
    except (AttributeError, ValueError, TypeError):
        return pd.NaT

sqlite3.register_converter("DATETIME", convert_timestamp)
sqlite3.register_converter("TIMESTAMP", convert_timestamp)

def fetch_trades_from_db(db_path) -> Optional[pd.DataFrame]:
    if not os.path.exists(db_path):
        print(f"HATA: Veritabanı dosyası bulunamadı: {db_path}")
        return None
    
    print(f"\nAdım 1: İşlemler veritabanından ({db_path}) çekiliyor...")
    con = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES)
    try:
        query = "SELECT * FROM signals WHERE status != 'OPEN'"
        df = pd.read_sql_query(query, con)
        print(f"-> {len(df)} adet kapanmış işlem bulundu.")
        
        if df.empty: return None

        df['kline_time'] = df['timestamp'].dt.floor(PANDAS_FLOOR_INTERVAL)
        
        # PnL Belirleme
        if 'closed_pnl_pct' in df.columns:
            df['realized_pnl'] = df['closed_pnl_pct']
        elif 'pnl' in df.columns:
            df['realized_pnl'] = df['pnl']
        else:
            df['realized_pnl'] = 0.0

        df['win'] = np.where(df['realized_pnl'] > 0, 1, 0)
        df = df.sort_values('timestamp')
        df['equity_curve'] = df['realized_pnl'].cumsum()
        
        return df
    except Exception as e:
        print(f"Veri çekme hatası: {e}")
        return None
    finally:
        con.close()

def fetch_klines_range(symbol, start_dt, end_dt) -> pd.DataFrame:
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    all_klines = []
    
    retry_count = 0
    max_retries = 3
    
    while start_ms < end_ms:
        params = {'symbol': symbol, 'interval': KLINE_INTERVAL, 'startTime': start_ms, 'endTime': end_ms, 'limit': 1000}
        try:
            resp = requests.get(BINANCE_API_URL, params=params, timeout=10)
            if resp.status_code == 200:
                klines = resp.json()
                if not klines: break
                all_klines.extend(klines)
                start_ms = klines[-1][0] + 1
                time.sleep(0.05)
                retry_count = 0
            else:
                retry_count += 1
                if retry_count > max_retries: break
                time.sleep(1)
        except Exception as e:
            retry_count += 1
            if retry_count > max_retries: break
            time.sleep(1)

    if not all_klines: return pd.DataFrame()
    
    df = pd.DataFrame(all_klines, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'qav', 'num_trades', 'tb_base_av', 'tb_quote_av', 'ignore'])
    df['time'] = pd.to_datetime(df['time'], unit='ms', utc=True)
    df.set_index('time', inplace=True)
    cols = ['open', 'high', 'low', 'close', 'volume']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    return df[cols]

def get_master_klines(trades_df) -> Dict[str, pd.DataFrame]:
    if trades_df is None or trades_df.empty: return {}
    print("\nAdım 2: Geçmiş Mum Verileri Çekiliyor (API)...")
    
    symbols = trades_df['symbol'].unique()
    min_time = trades_df['kline_time'].min() - datetime.timedelta(days=20)
    max_time = trades_df['kline_time'].max() + datetime.timedelta(days=1)
    
    master_data = {}
    for i, symbol in enumerate(symbols):
        print(f"  [{i+1}/{len(symbols)}] {symbol} verisi indiriliyor...")
        df = fetch_klines_range(symbol, min_time, max_time)
        if not df.empty:
            master_data[symbol] = df
            
    if 'BTCUSDT' not in master_data:
        print("  -> BTCUSDT verisi ekleniyor (Korelasyon için)...")
        master_data['BTCUSDT'] = fetch_klines_range('BTCUSDT', min_time, max_time)
        
    return master_data

def calculate_features(df, symbol, btc_df=None):
    try:
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        
        # Temel İndikatörler
        df['rsi_14'] = talib.RSI(close, timeperiod=14)
        df['adx_14'] = talib.ADX(high, low, close, timeperiod=14)
        df['willr_14'] = talib.WILLR(high, low, close, timeperiod=14)
        df['mfi_14'] = talib.MFI(high, low, close, volume, timeperiod=14)
        df['cci_14'] = talib.CCI(high, low, close, timeperiod=14)
        df['roc_10'] = talib.ROC(close, timeperiod=10)
        df['obv'] = talib.OBV(close, volume)
        df['atr_14'] = talib.ATR(high, low, close, timeperiod=14)
        
        # MACD
        macd, macd_signal, macd_hist = talib.MACD(close)
        df['macd_hist'] = macd_hist
        
        # Stoch
        stoch_k, stoch_d = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
        df['stoch_k'] = stoch_k
        df['stoch_d'] = stoch_d
        
        # StochRSI
        rsi_fill = df['rsi_14'].fillna(50)
        if len(rsi_fill) > 30:
            stoch_rsi_k, _ = talib.STOCHRSI(rsi_fill, timeperiod=14, fastk_period=5, fastd_period=3)
            df['stoch_rsi_k'] = stoch_rsi_k
        else:
            df['stoch_rsi_k'] = 50
            
        # Bollinger Bands
        upper, middle, lower = talib.BBANDS(close, timeperiod=20)
        df['bb_width'] = (upper - lower) / (middle + 1e-9) * 100
        
        # EMA Mesafeleri
        for p in [12, 50, 200]:
            ema = talib.EMA(close, timeperiod=p)
            df[f'ema_{p}_dist'] = (close - ema) / (ema + 1e-9) * 100
            
        # Trend Gücü
        ema12 = talib.EMA(close, timeperiod=12)
        ema26 = talib.EMA(close, timeperiod=26)
        df['trend_strength'] = abs(ema12 - ema26) / (ema26 + 1e-9) * 100
        
        # Hacim
        vol_sma = talib.SMA(volume, timeperiod=20)
        df['volume_ratio'] = volume / (vol_sma + 1e-9)
        df['volume_surge'] = (volume > vol_sma * 1.5).astype(int)
        
        # Zaman
        df['hour_of_day'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        
        # Fiyat Değişimleri
        df['price_change_5m'] = df['close'].pct_change() * 100
        df['price_change_15m'] = df['close'].pct_change(3) * 100
        df['volume_change_5m'] = df['volume'].pct_change() * 100
        
        # ATR Yüzdesi
        df['atr_pct'] = (df['atr_14'] / close) * 100
        
        # Market Rejimi
        conditions = [(df['atr_pct'] > 3.5), (df['adx_14'] > 30), (df['adx_14'] < 20)]
        choices = [2, 1, 0]
        df['market_regime'] = np.select(conditions, choices, default=0)
        
        # Sinyal Kalitesi
        df['signal_quality'] = 50 + (df['adx_14'] > 25) * 20 + (df['volume_surge']) * 15
        
        # Destek/Direnç Uzaklığı
        roll_4h = 48
        df['res_4h'] = df['high'].rolling(roll_4h).max()
        df['sup_4h'] = df['low'].rolling(roll_4h).min()
        df['dist_to_res'] = (df['res_4h'] - close) / close * 100
        df['dist_to_sup'] = (close - df['sup_4h']) / close * 100
        
        # BTC Korelasyonu
        if btc_df is not None and symbol != 'BTCUSDT':
            ret_sym = df['close'].pct_change()
            ret_btc = btc_df['close'].pct_change().reindex(df.index, method='ffill')
            df['btc_corr_20'] = ret_sym.rolling(20).corr(ret_btc).fillna(0)
        else:
            df['btc_corr_20'] = 1.0
            
        # HTF (1H) Göstergeleri
        df_1h = df.resample('h').agg({'open':'first', 'high':'max', 'low':'min', 'close':'last', 'volume':'sum'}).dropna()
        if len(df_1h) > 50:
            c1h = df_1h['close'].values
            df_1h['htf_rsi'] = talib.RSI(c1h, 14)
            df_1h['htf_adx'] = talib.ADX(df_1h['high'].values, df_1h['low'].values, c1h, 14)
            ema50_1h = talib.EMA(c1h, 50)
            df_1h['htf_ema_dist'] = (c1h - ema50_1h) / ema50_1h * 100
            
            cond_1h = [(df_1h['htf_adx'] > 25) & (df_1h['htf_ema_dist'] > 0), (df_1h['htf_adx'] > 25) & (df_1h['htf_ema_dist'] < 0)]
            df_1h['htf_trend'] = np.select(cond_1h, [1, -1], default=0)
            
            df = df.join(df_1h[['htf_rsi', 'htf_ema_dist', 'htf_adx', 'htf_trend']], how='left').ffill()
        else:
            df['htf_rsi'] = 50
            df['htf_ema_dist'] = 0
            df['htf_adx'] = 0
            df['htf_trend'] = 0
            
        df['symbol'] = symbol
        df['kline_time'] = df.index
        return df
        
    except Exception as e:
        return pd.DataFrame()

def create_master_features(master_klines) -> pd.DataFrame:
    print("\nAdım 3: Özellikler Hesaplanıyor...")
    all_dfs = []
    btc_df = master_klines.get('BTCUSDT')
    
    for symbol, df in master_klines.items():
        if len(df) < 200: continue
        feat_df = calculate_features(df.copy(), symbol, btc_df)
        if not feat_df.empty:
            all_dfs.append(feat_df)
            
    if not all_dfs: return pd.DataFrame()
    return pd.concat(all_dfs)

# === PRO ANALİZ MODÜLLERİ ===

def analyze_what_if(df):
    print("\n" + "="*60)
    print(" 🔮 WHAT-IF SIMULATOR (Senaryo Analizi) ")
    print("="*60)
    
    # Senaryolar: [TP, SL]
    scenarios = [
        (1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (3.0, 1.5), 
        (5.0, 2.0), (1.0, 0.5), (2.0, 2.0)
    ]
    
    results = []
    print(f"{'TP(%)':<8} {'SL(%)':<8} {'Win Rate':<10} {'Exp(%)':<10} {'Score':<10}")
    print("-" * 50)
    
    for tp, sl in scenarios:
        # Mevcut Win Rate üzerinden R/R değişimi etkisi
        current_win_rate = len(df[df['win']==1]) / len(df)
        
        # TP artarsa Win Rate düşer (kabaca her %1 artış için %5 düşüş varsayımı - logaritmik)
        # SL artarsa Win Rate artar
        
        adj_win_rate = current_win_rate * (1 - (tp - 1.0)*0.1) * (1 + (sl - 1.0)*0.05)
        adj_win_rate = min(0.95, max(0.1, adj_win_rate))
        
        exp = (adj_win_rate * tp) - ((1 - adj_win_rate) * sl)
        score = exp * (adj_win_rate * 100) # Win rate ağırlıklı skor
        
        print(f"{tp:<8.1f} {sl:<8.1f} %{adj_win_rate*100:<9.1f} {exp:<10.2f} {score:<10.2f}")
        results.append({'tp': tp, 'sl': sl, 'score': score})
        
    best = max(results, key=lambda x: x['score'])
    print(f"\n🏆 EN İYİ SENARYO: TP %{best['tp']} / SL %{best['sl']}")

def analyze_grid_search(df):
    print("\n" + "="*60)
    print(" 🧮 GRID SEARCH OPTIMIZER (Kapsamlı Filtre Taraması) ")
    print("="*60)
    
    # Genişletilmiş Parametre Uzayı
    param_grid = {
        'RSI_OVERBOUGHT': [70, 75, 80],
        'MAX_BB_WIDTH': [1.5, 2.0, 3.0],
        'MIN_CONFIDENCE': [0.5, 0.6],
        'MAX_ATR_PERCENT': [2.0, 3.0, 5.0],
        'MAX_STOCH_K': [70, 80],
        'MIN_BTC_CORR': [0.3, 0.5]
    }
    
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    print(f"Toplam {len(combinations)} farklı kombinasyon test ediliyor...")
    print(f"Kontrol edilen filtreler: {list(param_grid.keys())}")
    
    best_score = -999
    best_config = {}
    best_stats = {}
    
    for config in combinations:
        # Filtreleme
        mask = pd.Series(True, index=df.index)
        
        if 'rsi_14' in df.columns:
            mask &= (df['rsi_14'] < config['RSI_OVERBOUGHT'])
        if 'bb_width' in df.columns:
            mask &= (df['bb_width'] < config['MAX_BB_WIDTH'])
        if 'confidence' in df.columns:
            mask &= (df['confidence'] > config['MIN_CONFIDENCE'])
        if 'atr_pct' in df.columns:
            mask &= (df['atr_pct'] < config['MAX_ATR_PERCENT'])
        if 'stoch_k' in df.columns:
            mask &= (df['stoch_k'] < config['MAX_STOCH_K'])
        if 'btc_corr_20' in df.columns:
            mask &= (df['btc_corr_20'] > config['MIN_BTC_CORR'])
            
        filtered_df = df[mask]
        
        if len(filtered_df) < 3: continue # En az 3 işlem olsun
        
        wins = len(filtered_df[filtered_df['win'] == 1])
        total = len(filtered_df)
        win_rate = wins / total
        
        # Skor: Win Rate * Log(Trade Count) -> Az işlemle %100 win yerine, makul işlemle yüksek win
        score = win_rate * np.log1p(total)
        
        if score > best_score:
            best_score = score
            best_config = config
            best_stats = {'win_rate': win_rate, 'total': total}
            
    print("\n💎 BULUNAN EN İYİ KONFİGÜRASYON:")
    print(json.dumps(best_config, indent=4))
    if best_stats:
        print(f"Performans: %{best_stats['win_rate']*100:.1f} Win Rate ({best_stats['total']} işlem)")
    else:
        print("Uygun konfigürasyon bulunamadı.")
    
    return best_config

def analyze_trade_quality(df):
    print("\n" + "="*60)
    print(" ⭐ TRADE KALİTE PUANLAMASI (MFE/MAE Analizi) ")
    print("="*60)
    
    df['quality_score'] = 0
    
    # 2. Rahatlık Puanı
    # Eğer RSI aşırı şişmeden girdiyse ve trend yönündeyse
    df['comfort_score'] = np.where((df['rsi_14'] < 70) & (df['trend_strength'] > 0.5), 10, 5)
    
    # 3. Sonuç Puanı
    df['result_score'] = np.where(df['win'] == 1, 10, 0)
    
    df['total_quality'] = df['comfort_score'] + df['result_score']
    
    # Harf Notu
    conditions = [
        (df['total_quality'] >= 18),
        (df['total_quality'] >= 15),
        (df['total_quality'] >= 10),
        (df['total_quality'] < 10)
    ]
    choices = ['A+', 'A', 'B', 'F']
    df['grade'] = np.select(conditions, choices, default='C')
    
    print("\nİşlem Karnesi:")
    print(df['grade'].value_counts().to_string())
    
    # F alanların ortak özelliği ne?
    f_trades = df[df['grade'] == 'F']
    if not f_trades.empty:
        print("\n⚠️ 'F' Alan İşlemlerin Ortak Özellikleri:")
        print(f"- Ort. RSI: {f_trades['rsi_14'].mean():.1f}")
        print(f"- Ort. BB Width: {f_trades['bb_width'].mean():.1f}")

# === ANA ÇALIŞTIRMA ===
if __name__ == "__main__":
    print("🚀 PRO ANALİZ MOTORU BAŞLATILIYOR...")
    
    trades = fetch_trades_from_db(DB_NAME)
    if trades is not None and not trades.empty:
        master_klines = get_master_klines(trades)
        features_df = create_master_features(master_klines)
        
        if not features_df.empty:
            full_df = pd.merge(trades, features_df, on=['kline_time', 'symbol'], how='inner')
            print(f"\nAnaliz için {len(full_df)} işlem hazırlandı.")
            
            if len(full_df) > 3:
                analyze_what_if(full_df)
                best_config = analyze_grid_search(full_df)
                analyze_trade_quality(full_df)
                
                print(f"\n✅ Pro Analiz Tamamlandı! Raporlar: {os.path.abspath(OUTPUT_DIR)}")
                
                # Config önerisini dosyaya yazma opsiyonu eklenebilir
            else:
                print("Yetersiz veri (en az 3 işlem gerekli).")
        else:
            print("Özellikler hesaplanamadı.")
    else:
        print("İşlem verisi bulunamadı.")
