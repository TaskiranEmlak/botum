# ==========================================================
# train.py (v38 - Ensemble Modeli Eğitim Betiği)
# ==========================================================
#
# AMAÇ:
# 1. Binance API'den yüksek hacimli semboller için 5 dakikalık veri çekmek.
# 2. 'strategy_engine.py' (v38) ile %100 uyumlu 30 adet özelliği hesaplamak.
# 3. v38'in 1:1 R/R (%1 TP / %1 SL) stratejisine göre 3 sınıflı (BUY, SELL, NÖTR)
#    etiketleme (target) yapmak.
# 4. Veriyi 'StandardScaler' ile ölçekleyip 'ml_scaler_v24_ensemble.pkl' olarak kaydetmek.
# 5. XGBoost, LightGBM ve RandomForest modellerini eğitip 'v24_*.pkl' olarak kaydetmek.
# 6. 'strategy_engine.py' (v38) içindeki filtre kurallarını (Güven, RSI, ATR)
#    kullanarak test seti üzerinde detaylı bir backtest ve performans raporu oluşturmak.
#
# GEREKLİ KÜTÜPHANELER:
# pip install pandas numpy requests ta-lib xgboost lightgbm scikit-learn numba imbalanced-learn matplotlib
#

import pandas as pd
import numpy as np
import requests
import time
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
from numba import njit
import logging

# Makine Öğrenimi Kütüphaneleri
try:
    import talib
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.model_selection import RandomizedSearchCV, cross_val_score
    from imblearn.over_sampling import SMOTE # Dengesiz veriseti için
except ImportError as e:
    print(f"Kritik kütüphaneler eksik: {e}")
    print("Lütfen 'pip install pandas numpy requests ta-lib xgboost lightgbm scikit-learn numba imbalanced-learn matplotlib' komutlarını çalıştırın.")
    exit(1)

# === 1. AYARLAR VE SABİTLER ===

# --- Veri Çekme Ayarları (OPTİMİZE - DAHA FAZLA VERİ) ---
BINANCE_API_URL = "https://fapi.binance.com/fapi/v1/klines"
SYMBOLS_TO_TRAIN = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT",
    "AVAXUSDT", "TRXUSDT", "DOTUSDT", "LINKUSDT", "MATICUSDT", "TONUSDT", "SHIBUSDT",
    "ICPUSDT", "LTCUSDT", "BCHUSDT", "ATOMUSDT", "UNIUSDT", "NEARUSDT", "OPUSDT",
    "FILUSDT", "INJUSDT", "ETCUSDT", "IMXUSDT", "HBARUSDT", "TIAUSDT", "XMRUSDT",
    "APTUSDT", "RNDRUSDT", "GRTUSDT", "STXUSDT", "ARBUSDT", "VETUSDT", "MKRUSDT",
    "RUNEUSDT", "ALGOUSDT", "SEIUSDT", "AAVEUSDT", "EGLDUSDT", "FLOWUSDT",
    # DAHA FAZLA SEMBOL EKLENDİ (daha fazla veri = daha iyi model)
    "SUIUSDT", "FTMUSDT", "THETAUSDT", "EOSUSDT", "AAVEUSDT", "SANDUSDT", "MANAUSDT",
    "AXSUSDT", "GALAUSDT", "CHZUSDT", "ENJUSDT", "BATUSDT", "ZECUSDT", "DASHUSDT"
]
KLINE_INTERVAL = "5m"
KLINE_LIMIT_PER_FETCH = 1000
TOTAL_KLINES_PER_SYMBOL = 15000  # 10000 → 15000 (daha fazla veri = ~50 gün)
DATA_CACHE_FILE = "training_data_cache.pkl"

# --- Özellik Mühendisliği (strategy_engine.py v38 ile %100 UYUMLU + OPTİMİZE) ---
# ÖNEMLİ: significant_features_stats.csv'den en önemli feature'lar eklendi
FEATURE_NAMES = [
    'rsi_14', 'macd_hist', 'stoch_k', 'stoch_d', 'willr_14', 'mfi_14',
    'stoch_rsi_k', 'adx_14', 'cci_14', 'roc_10',
    'ema_12_dist', 'ema_50_dist', 'ema_200_dist',
    'atr_pct', 'bb_width', 'trend_strength',
    'volume_ratio', 'volume_surge', 'obv',
    'market_regime', 'signal_quality',
    'htf_rsi', 'htf_ema_dist', 'htf_adx', 'htf_trend',
    'hour_of_day', 'day_of_week', 'dist_to_res', 'dist_to_sup', 'btc_corr_20',
    # YENİ: En önemli feature'lar (significant_features_stats.csv'den)
    'price_change_5m', 'price_change_15m'  # En yüksek t-stat değerleri
]

# --- Etiketleme (Labeling) Ayarları (strategy_engine.py v38'i taklit eder) ---
# v38 stratejisi %1 TP ve %1 SL (1:1 R/R) kullanır
# v38 stratejisi ATR tabanlı dinamik hedef kullanır
ATR_MULTIPLIER = 2.0  # Hedef: 2 ATR (Volatiliteye göre dinamik)
# PCT_TARGET = 0.010  # ESKİ: Sabit %1.0 (İptal edildi)
HORIZON_BARS = 12   # Gelecekteki 1 saat (12 * 5dk) içinde hedefe ulaşmalı

# --- Model Kayıt Adları (strategy_engine.py v38 ile %100 UYUMLU) ---
MODEL_XGB_FILE = 'ml_model_v24_xgb.pkl'
MODEL_LGBM_FILE = 'ml_model_v24_lgbm.pkl'
MODEL_RF_FILE = 'ml_model_v24_rf.pkl'
SCALER_FILE = 'ml_scaler_v24_ensemble.pkl'

# --- Backtest Filtreleri (strategy_engine.py v38 ile %100 UYUMLU) ---
BACKTEST_MIN_CONFIDENCE = 0.70
BACKTEST_REVERSAL_RSI_LOW = 40
BACKTEST_REVERSAL_RSI_HIGH = 60
BACKTEST_MAX_ATR_PERCENT = 3.5

# Loglama ayarı
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("train.py")

# === 2. VERİ ÇEKME FONKSİYONLARI ===

def fetch_klines(symbol: str, limit: int) -> Optional[pd.DataFrame]:
    """Binance API'den tek bir sembol için mum verisi çeker."""
    logger.info(f"API'den {symbol} için {limit} adet mum verisi çekiliyor...")
    all_klines = []
    end_time = None
    
    fetches_needed = (limit + KLINE_LIMIT_PER_FETCH - 1) // KLINE_LIMIT_PER_FETCH
    
    for _ in range(fetches_needed):
        params = {
            'symbol': symbol,
            'interval': KLINE_INTERVAL,
            'limit': min(limit - len(all_klines), KLINE_LIMIT_PER_FETCH)
        }
        if end_time:
            params['endTime'] = end_time

        try:
            resp = requests.get(BINANCE_API_URL, params=params, timeout=10)
            resp.raise_for_status()
            klines = resp.json()
            if not klines:
                break
            
            all_klines = klines + all_klines
            end_time = klines[0][0] - 1 # Bir sonraki fetch için başlangıç zamanı
            time.sleep(0.5) # API rate limit
            
        except Exception as e:
            logger.error(f"HATA: {symbol} verisi çekilemedi: {e}")
            return None
            
    if not all_klines:
        logger.warning(f"UYARI: {symbol} için hiç veri bulunamadı.")
        return None

    df = pd.DataFrame(all_klines, columns=[
        'time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
        'taker_buy_quote_asset_volume', 'ignore'
    ])
    df['time'] = pd.to_datetime(df['time'], unit='ms')
    df.set_index('time', inplace=True)
    cols_to_numeric = ['open', 'high', 'low', 'close', 'volume']
    df[cols_to_numeric] = df[cols_to_numeric].apply(pd.to_numeric, errors='coerce')
    for col in cols_to_numeric:
        df[col] = df[col].astype(np.float64)
        
    df = df[~df.index.duplicated(keep='last')] # Duplike verileri temizle
    logger.info(f"-> {symbol} için {len(df)} adet mum verisi başarıyla çekildi.")
    return df[cols_to_numeric]

def get_all_training_data() -> Dict[str, pd.DataFrame]:
    """Tüm semboller için verileri çeker veya cache'den yükler."""
    if os.path.exists(DATA_CACHE_FILE):
        logger.info(f"Veri cache'den yükleniyor: {DATA_CACHE_FILE}")
        with open(DATA_CACHE_FILE, 'rb') as f:
            return pickle.load(f)
            
    logger.info("Cache bulunamadı. API'den tüm semboller için veri çekilecek...")
    master_data = {}
    for symbol in SYMBOLS_TO_TRAIN:
        df = fetch_klines(symbol, TOTAL_KLINES_PER_SYMBOL)
        if df is not None and not df.empty:
            master_data[symbol] = df
            
    with open(DATA_CACHE_FILE, 'wb') as f:
        pickle.dump(master_data, f)
    logger.info(f"Veri cache'e kaydedildi: {DATA_CACHE_FILE}")
    
    return master_data

# === 3. ÖZELLİK MÜHENDİSLİĞİ (strategy_engine.py v38 ile %100 UYUMLU) ===

def create_features(df: pd.DataFrame, df_btc: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Verilen DataFrame için v38'in 30 özelliğini hesaplar.
    Bu fonksiyon 'strategy_engine.py' ve 'analiz.py' dosyalarınızdaki mantığı kopyalar.
    """
    if len(df) < 200:
        logger.warning("Yetersiz veri (en az 200 mum gerekli), özellik hesaplanamıyor.")
        return pd.DataFrame()
        
    df = df.copy()
    
    close = df['close'].values.astype(np.float64)
    high = df['high'].values.astype(np.float64)
    low = df['low'].values.astype(np.float64)
    volume = df['volume'].values.astype(np.float64)

    # TA-Lib Göstergeleri (Grup 1)
    df['rsi_14'] = talib.RSI(close, timeperiod=14)
    df['adx_14'] = talib.ADX(high, low, close, timeperiod=14)
    df['willr_14'] = talib.WILLR(high, low, close, timeperiod=14)
    df['mfi_14'] = talib.MFI(high, low, close, volume, timeperiod=14)
    df['cci_14'] = talib.CCI(high, low, close, timeperiod=14)
    df['roc_10'] = talib.ROC(close, timeperiod=10)
    df['obv'] = talib.OBV(close, volume)
    df['atr_14'] = talib.ATR(high, low, close, timeperiod=14)
    df['macd'], _, df['macd_hist'] = talib.MACD(close)
    df['stoch_k'], df['stoch_d'] = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
    
    rsi_for_stoch = df['rsi_14'].fillna(50)
    if len(rsi_for_stoch[rsi_for_stoch.notna()]) >= (14 + 5 + 3 - 1):
        df['stoch_rsi_k'], _ = talib.STOCHRSI(rsi_for_stoch, timeperiod=14, fastk_period=5, fastd_period=3)
    else:
        df['stoch_rsi_k'] = 50.0

    # EMA Mesafeleri (Grup 2)
    df['ema_12'] = talib.EMA(close, timeperiod=12)
    df['ema_26'] = talib.EMA(close, timeperiod=26)
    df['ema_50'] = talib.EMA(close, timeperiod=50)
    df['ema_200'] = talib.EMA(close, timeperiod=200)
    df['ema_12_dist'] = (close - df['ema_12']) / (df['ema_12'] + 1e-9) * 100
    df['ema_50_dist'] = (close - df['ema_50']) / (df['ema_50'] + 1e-9) * 100
    df['ema_200_dist'] = (close - df['ema_200']) / (df['ema_200'] + 1e-9) * 100

    # Yüzdesel ve Oran Özellikleri (Grup 3)
    df['bb_upper'], df['bb_middle'], _ = talib.BBANDS(close, timeperiod=20)
    df['atr_pct'] = (df['atr_14'] / (close + 1e-9)) * 100
    df['bb_width'] = (df['bb_upper'] - df['bb_middle']) / (df['bb_middle'] + 1e-9) * 100
    df['trend_strength'] = abs(df['ema_12'] - df['ema_26']) / (df['ema_26'] + 1e-9) * 100
    
    # YENİ: En önemli feature'lar (significant_features_stats.csv'den)
    # Price Change 5m (En yüksek t-stat: 4.22)
    df['price_change_5m'] = df['close'].pct_change(1) * 100  # Son 1 bar (5 dakika)
    # Price Change 15m (3. yüksek t-stat: 3.29)
    df['price_change_15m'] = df['close'].pct_change(3) * 100  # Son 3 bar (15 dakika)
    
    # Hacim Özellikleri (Grup 4)
    df['volume_sma_20'] = talib.SMA(volume, timeperiod=20)
    df['volume_ratio'] = df['volume'] / (df['volume_sma_20'] + 1e-9)
    df['volume_surge'] = (df['volume'] > df['volume_sma_20'] * 1.5).astype(int)

    # Zaman Özellikleri (Grup 5)
    df['hour_of_day'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek

    # Destek/Direnç (Grup 6)
    rolling_window = 48 # 4 saatlik pencere (48 * 5dk)
    df['res_4h'] = df['high'].rolling(rolling_window).max()
    df['sup_4h'] = df['low'].rolling(rolling_window).min()
    df['dist_to_res'] = (df['res_4h'] - df['close']) / (df['close'] + 1e-9) * 100
    df['dist_to_sup'] = (df['close'] - df['sup_4h']) / (df['close'] + 1e-9) * 100

    # Rejim ve Kalite (Grup 7)
    conditions = [(df['atr_pct'] > 3.5), (df['adx_14'] > 30), (df['adx_14'] < 20)]
    choices = [2, 1, 0] # 2: Volatil, 1: Trend, 0: Yatay
    df['market_regime'] = np.select(conditions, choices, default=0)
    quality_score = pd.Series(50.0, index=df.index)
    quality_score += (df['adx_14'] > 25).astype(float) * 20
    quality_score += df['volume_surge'] * 15
    df['signal_quality'] = quality_score.clip(0, 100)

    # HTF (1 Saatlik) Özellikler (Grup 8)
    df_1h = df.resample('h').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    if len(df_1h) > 51:
        close_1h, high_1h, low_1h = df_1h['close'].values, df_1h['high'].values, df_1h['low'].values
        df_1h['htf_rsi'] = talib.RSI(close_1h, timeperiod=14)
        df_1h['htf_ema_50'] = talib.EMA(close_1h, timeperiod=50)
        df_1h['htf_ema_dist'] = (close_1h - df_1h['htf_ema_50']) / (df_1h['htf_ema_50'] + 1e-9) * 100
        df_1h['htf_adx'] = talib.ADX(high_1h, low_1h, close_1h, timeperiod=14)
        conditions_1h = [(df_1h['htf_adx'] > 20) & (df_1h['htf_ema_dist'] > 0.1), (df_1h['htf_adx'] > 20) & (df_1h['htf_ema_dist'] < -0.1)]
        choices_1h = [1, -1] # 1: Yükseliş, -1: Düşüş
        df_1h['htf_trend'] = np.select(conditions_1h, choices_1h, default=0)
        
        df = df.join(df_1h[['htf_rsi', 'htf_ema_dist', 'htf_adx', 'htf_trend']], how='left').ffill()
    else:
        df[['htf_rsi', 'htf_ema_dist', 'htf_adx', 'htf_trend']] = [50.0, 0.0, 20.0, 0]

    # BTC Korelasyonu (Grup 9)
    if df_btc is None:
        df['btc_corr_20'] = 0.0 # BTCUSDT'nin kendisi veya veri yoksa
    else:
        returns_sym = df['close'].pct_change()
        returns_btc = df_btc['close'].pct_change().reindex(df.index, method='ffill')
        df['btc_corr_20'] = returns_sym.rolling(20).corr(returns_btc)

    return df

# === 4. ETİKETLEME (TARGET) FONKSİYONU ===

@njit
def compute_labels_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray,
                         horizon: int, atr_multiplier: float) -> np.ndarray:
    """
    Numba kullanarak 3 sınıflı (0, 1, 2) etiketlemeyi hızla hesaplar.
    Strateji: Gelecekteki 'horizon' mum içinde (ATR * multiplier) hedefine ulaşırsa.
    Sınıflar: 0=NÖTR/SL, 1=BUY (TP), 2=SELL (TP)
    """
    n = len(close)
    labels = np.zeros(n, dtype=np.int32)
    
    for i in range(n - horizon):
        # DİNAMİK HEDEF: ATR tabanlı
        dynamic_target = atr[i] * atr_multiplier
        
        # Eğer ATR çok düşükse (sıfıra yakınsa), işlem açma (Noise)
        if dynamic_target < (close[i] * 0.002): # %0.2'den küçük hedef değmez
            labels[i] = 0
            continue

        buy_tp_price = close[i] + dynamic_target
        buy_sl_price = close[i] - dynamic_target
        
        sell_tp_price = close[i] - dynamic_target
        sell_sl_price = close[i] + dynamic_target
        
        # BUY Sinyali Arama (Hedef 1)
        # SL'den önce TP'ye ulaşmalı
        buy_signal_found = 0 # 0: yok, 1: TP, -1: SL
        for j in range(i + 1, i + 1 + horizon):
            if high[j] >= buy_tp_price:
                buy_signal_found = 1
                break
            if low[j] <= buy_sl_price:
                buy_signal_found = -1
                break
        
        # SELL Sinyali Arama (Hedef 2)
        # SL'den önce TP'ye ulaşmalı
        sell_signal_found = 0 # 0: yok, 1: TP, -1: SL
        for j in range(i + 1, i + 1 + horizon):
            if low[j] <= sell_tp_price:
                sell_signal_found = 1
                break
            if high[j] >= sell_sl_price:
                sell_signal_found = -1
                break

        # Öncelik: Kazanan sinyallere öncelik ver
        if buy_signal_found == 1:
            labels[i] = 1
        elif sell_signal_found == 1:
            labels[i] = 2
        else:
            labels[i] = 0 # NÖTR veya SL
            
    return labels

def create_master_dataframe(all_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tüm verileri işler, etiketler ve tek bir DataFrame'de birleştirir."""
    
    if "BTCUSDT" not in all_data:
        logger.error("Eğitim için BTCUSDT verisi şart. Betik durduruluyor.")
        return pd.DataFrame()
        
    logger.info("BTCUSDT için özellikler hesaplanıyor (Referans)...")
    df_btc_features = create_features(all_data["BTCUSDT"], df_btc=None)
    # BTC'nin kendisi için korelasyonu 1 yap
    df_btc_features['btc_corr_20'] = 1.0 
    
    all_symbol_dfs = [df_btc_features]
    
    for symbol, df in all_data.items():
        if symbol == "BTCUSDT":
            continue
            
        logger.info(f"{symbol} için özellikler hesaplanıyor...")
        try:
            df_features = create_features(df, df_btc=all_data["BTCUSDT"])
            all_symbol_dfs.append(df_features)
        except Exception as e:
            logger.error(f"HATA: {symbol} işlenirken: {e}")
            
    logger.info("Tüm sembollerin verileri birleştiriliyor...")
    master_df = pd.concat(all_symbol_dfs)
    
    logger.info("Etiketler (Target) Numba ile hesaplanıyor...")
    # ATR tabanlı etiketleme için ATR array'ini al
    atr_values = master_df['atr_14'].values.astype(np.float64)
    
    labels = compute_labels_numba(
        master_df['high'].values,
        master_df['low'].values,
        master_df['close'].values,
        atr_values,
        HORIZON_BARS,
        ATR_MULTIPLIER
    )
    master_df['target'] = labels
    
    # === SELL ETİKETLERİ İÇİN EK KOŞULLAR (Post-Processing) ===
    # SELL sinyali sadece şu koşullarda geçerli:
    # 1. RSI > 60 (overbought bölgesine yakın)
    # 2. HTF trend aşağı veya yatay (htf_trend <= 0)
    # Bu koşullar sağlanmazsa SELL → NÖTR (0) olur
    
    logger.info("SELL etiketleri için ek koşullar uygulanıyor (RSI>60, HTF trend<=0)...")
    
    sell_mask = master_df['target'] == 2
    invalid_sell_mask = sell_mask & (
        (master_df['rsi_14'] < 60) |  # RSI düşükse SELL yapma
        (master_df['htf_trend'] > 0)   # HTF trend yukarıysa SELL yapma
    )
    
    # Geçersiz SELL'leri NÖTR yap
    invalid_count = invalid_sell_mask.sum()
    master_df.loc[invalid_sell_mask, 'target'] = 0
    logger.info(f"  → {invalid_count} adet zayıf SELL etiketi NÖTR'e dönüştürüldü")
    
    logger.info("Veriseti temizleniyor (NaN, Inf)...")
    master_df = master_df.replace([np.inf, -np.inf], np.nan)
    master_df = master_df.dropna(subset=FEATURE_NAMES + ['target'])
    
    logger.info(f"Eğitim için {len(master_df)} adet örnek hazırlandı.")
    logger.info(f"Sınıf Dağılımı (İyileştirilmiş):\n{master_df['target'].value_counts(normalize=True)}")
    
    return master_df

# === 5. EĞİTİM VE KAYDETME ===

def optimize_hyperparameters(X_train, y_train, X_test, y_test, model_type='lgbm'):
    """Hyperparameter optimization ile en iyi parametreleri bulur (OPTİMİZE)"""
    logger.info(f"🔍 {model_type.upper()} için Hyperparameter Optimization başlatılıyor...")
    
    if model_type == 'lgbm':
        base_model = lgb.LGBMClassifier(
            objective='multiclass',
            num_class=3,
            n_jobs=-1,
            random_state=42,
            verbose=-1
        )
        param_distributions = {
            'n_estimators': [300, 500, 700, 1000],
            'learning_rate': [0.01, 0.03, 0.05, 0.07],
            'num_leaves': [31, 50, 70, 100],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'subsample': [0.7, 0.8, 0.9],
            'max_depth': [5, 7, 10, -1]
        }
        scoring = 'f1_weighted'  # Precision ve Recall'u dengeler
        
    elif model_type == 'xgb':
        base_model = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=3,
            n_jobs=-1,
            random_state=42,
            eval_metric='mlogloss'
        )
        param_distributions = {
            'n_estimators': [300, 500, 700, 1000],
            'learning_rate': [0.01, 0.03, 0.05, 0.07],
            'max_depth': [5, 7, 10, 12],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'subsample': [0.7, 0.8, 0.9],
            'min_child_weight': [1, 3, 5]
        }
        scoring = 'f1_weighted'
        
    else:  # rf
        base_model = RandomForestClassifier(
            n_jobs=-1,
            random_state=42,
            class_weight='balanced'
        )
        param_distributions = {
            'n_estimators': [200, 300, 500, 700],
            'max_depth': [10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        scoring = 'f1_weighted'
    
    # RandomizedSearchCV (GridSearchCV'den daha hızlı)
    random_search = RandomizedSearchCV(
        base_model,
        param_distributions,
        n_iter=30,  # 30 kombinasyon dene
        cv=3,  # 3-fold cross-validation
        scoring=scoring,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    logger.info(f"✅ {model_type.upper()} En İyi Parametreler: {random_search.best_params_}")
    logger.info(f"✅ {model_type.upper()} En İyi F1-Score: {random_search.best_score_:.4f}")
    
    # Test setinde doğrulama
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    logger.info(f"📊 Test Seti Performansı - F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
    
    return best_model

def train_and_save_models(X: pd.DataFrame, y: pd.Series):
    """Veriyi ölçekler, modelleri eğitir ve 4 .pkl dosyasını kaydeder (OPTİMİZE)."""
    
    logger.info("Adım 5.1: Veri Ölçekleyici (StandardScaler) hazırlanıyor...")
    # ÖNEMLİ: Scaler'ı tüm X verisi üzerinde fit etmeliyiz (X_train + X_test)
    # Canlıda gelen veri de bu dağılıma göre ölçeklenecek
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    logger.info(f"Scaler '{SCALER_FILE}' olarak kaydediliyor...")
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
        
    logger.info("Adım 5.2: Zaman Serisi Bölme (TimeSeriesSplit) hazırlanıyor...")
    # Finansal verilerde 'train_test_split' kullanılmamalıdır!
    # Geleceği tahmin etmek için geçmişi kullanmalıyız (data leakage önlemi).
    tscv = TimeSeriesSplit(n_splits=5)
    
    # Son bölünmüş seti (en güncel) test için al
    train_index, test_index = list(tscv.split(X_scaled))[-1]
    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    logger.info(f"Train seti: {len(X_train)} | Test seti: {len(X_test)}")
    
    # Adım 5.3: Dengesiz Sınıfları Dengeleme (SMOTE + Class Weight Kombinasyonu)
    logger.info("Adım 5.3: Sınıf Dengesizliği SMOTE + Class Weight ile gideriliyor...")
    logger.info(f"SMOTE Öncesi (Train): \n{y_train.value_counts(normalize=True)}")
    
    # SMOTE denemesi
    try:
        # k_neighbors'ı azınlık sınıfına göre ayarla
        min_class_count = min(y_train.value_counts())
        k_neighbors = min(5, min_class_count - 1)  # En az 2 örnek olmalı
        if k_neighbors < 2:
            raise ValueError("Azınlık sınıfı çok küçük")
            
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        logger.info(f"✅ SMOTE Sonrası (Train): \n{y_train_res.value_counts(normalize=True)}")
        use_class_weight = None  # SMOTE yapıldıysa ağırlığa gerek yok
        use_smote = True
    except (ValueError, Exception) as e:
        logger.warning(f"SMOTE Hatası: {e}")
        logger.warning("SMOTE atlanıyor, 'class_weight=balanced' kullanılacak.")
        X_train_res, y_train_res = X_train, y_train
        use_class_weight = 'balanced'
        use_smote = False

    # Adım 5.4: OPTİMİZE MODEL EĞİTİMİ (Hyperparameter Optimization ile)
    
    # Model 1: LightGBM (OPTİMİZE)
    logger.info("\n" + "="*80)
    logger.info("Model 1/3 (LightGBM) - OPTİMİZE EĞİTİM")
    logger.info("="*80)
    
    # Hyperparameter optimization (isteğe bağlı - uzun sürer)
    USE_HYPEROPT = False  # False yaparsanız hızlı eğitim yapar
    
    if USE_HYPEROPT:
        model_lgbm = optimize_hyperparameters(X_train_res, y_train_res, X_test, y_test, 'lgbm')
    else:
        # Hızlı eğitim (optimize edilmiş parametreler)
        model_lgbm = lgb.LGBMClassifier(
            objective='multiclass',
            num_class=3,
            n_estimators=700,  # 500 → 700
            learning_rate=0.03,  # 0.05 → 0.03 (daha yavaş öğrenme = daha iyi genelleme)
            num_leaves=50,  # 31 → 50
            n_jobs=-1,
            random_state=42,
            class_weight=use_class_weight,
            colsample_bytree=0.8,
            subsample=0.8,
            max_depth=10,  # Overfitting önleme
            verbose=-1
        )
        model_lgbm.fit(X_train_res, y_train_res,
                       eval_set=[(X_test, y_test)],
                       eval_metric='multi_logloss',
                       callbacks=[lgb.early_stopping(100, verbose=False)])
    
    # Cross-validation ile doğrulama
    cv_scores = cross_val_score(model_lgbm, X_train_res, y_train_res, cv=3, scoring='f1_weighted', n_jobs=-1)
    logger.info(f"✅ LightGBM Cross-Validation F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    logger.info(f"LightGBM '{MODEL_LGBM_FILE}' olarak kaydediliyor...")
    with open(MODEL_LGBM_FILE, 'wb') as f:
        pickle.dump(model_lgbm, f)

    # Model 2: XGBoost (OPTİMİZE)
    logger.info("\n" + "="*80)
    logger.info("Model 2/3 (XGBoost) - OPTİMİZE EĞİTİM")
    logger.info("="*80)
    
    if USE_HYPEROPT:
        model_xgb = optimize_hyperparameters(X_train_res, y_train_res, X_test, y_test, 'xgb')
    else:
        model_xgb = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=3,
            n_estimators=700,  # 500 → 700
            learning_rate=0.03,  # 0.05 → 0.03
            n_jobs=-1,
            random_state=42,
            early_stopping_rounds=100,
            eval_metric='mlogloss',
            colsample_bytree=0.8,
            subsample=0.8,
            max_depth=10,  # Overfitting önleme
            min_child_weight=3  # Overfitting önleme
        )
        model_xgb.fit(X_train_res, y_train_res, eval_set=[(X_test, y_test)], verbose=False)
    
    # Cross-validation için early stopping olmadan ayrı model (XGBoost early stopping CV ile uyumsuz)
    model_xgb_cv = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=3,
        n_estimators=700,
        learning_rate=0.03,
        n_jobs=-1,
        random_state=42,
        eval_metric='mlogloss',
        colsample_bytree=0.8,
        subsample=0.8,
        max_depth=10,
        min_child_weight=3
    )
    cv_scores = cross_val_score(model_xgb_cv, X_train_res, y_train_res, cv=3, scoring='f1_weighted', n_jobs=-1)
    logger.info(f"✅ XGBoost Cross-Validation F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    logger.info(f"XGBoost '{MODEL_XGB_FILE}' olarak kaydediliyor...")
    with open(MODEL_XGB_FILE, 'wb') as f:
        pickle.dump(model_xgb, f)

    # Model 3: Random Forest (OPTİMİZE)
    logger.info("\n" + "="*80)
    logger.info("Model 3/3 (Random Forest) - OPTİMİZE EĞİTİM")
    logger.info("="*80)
    
    if USE_HYPEROPT:
        model_rf = optimize_hyperparameters(X_train, y_train, X_test, y_test, 'rf')
    else:
        # RF için SMOTE'suz veriyi kullanalım (genellikle daha iyi genelleme yapar)
        model_rf = RandomForestClassifier(
            n_estimators=500,  # 300 → 500
            max_depth=20,  # 15 → 20
            n_jobs=-1,
            random_state=42,
            class_weight='balanced',
            min_samples_split=5,  # Overfitting önleme
            min_samples_leaf=2,  # Overfitting önleme
            max_features='sqrt'  # Overfitting önleme
        )
        model_rf.fit(X_train, y_train)
    
    cv_scores = cross_val_score(model_rf, X_train, y_train, cv=3, scoring='f1_weighted', n_jobs=-1)
    logger.info(f"✅ Random Forest Cross-Validation F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    logger.info(f"Random Forest '{MODEL_RF_FILE}' olarak kaydediliyor...")
    with open(MODEL_RF_FILE, 'wb') as f:
        pickle.dump(model_rf, f)
    
    # Ensemble Performans Raporu
    logger.info("\n" + "="*80)
    logger.info("📊 ENSEMBLE MODEL PERFORMANS RAPORU")
    logger.info("="*80)
    
    # Test setinde ensemble tahminleri
    proba_lgbm = model_lgbm.predict_proba(X_test)
    proba_xgb = model_xgb.predict_proba(X_test)
    proba_rf = model_rf.predict_proba(X_test)
    
    # Weighted voting (LightGBM ve XGBoost'a daha fazla ağırlık)
    weights = np.array([0.4, 0.4, 0.2])  # LGBM, XGB, RF
    avg_proba = (weights[0] * proba_lgbm + weights[1] * proba_xgb + weights[2] * proba_rf)
    ensemble_pred = np.argmax(avg_proba, axis=1)
    
    ensemble_f1 = f1_score(y_test, ensemble_pred, average='weighted', zero_division=0)
    ensemble_precision = precision_score(y_test, ensemble_pred, average='weighted', zero_division=0)
    ensemble_recall = recall_score(y_test, ensemble_pred, average='weighted', zero_division=0)
    
    logger.info(f"🎯 ENSEMBLE F1-Score: {ensemble_f1:.4f}")
    logger.info(f"🎯 ENSEMBLE Precision: {ensemble_precision:.4f}")
    logger.info(f"🎯 ENSEMBLE Recall: {ensemble_recall:.4f}")
    logger.info("="*80)
        
    logger.info("✅ Tüm modeller (XGB, LGBM, RF) ve Scaler başarıyla eğitildi ve kaydedildi.")
    
    # Test verilerini ve eğitilmiş modelleri backtest için döndür
    return X[FEATURE_NAMES].iloc[test_index], y_test, model_lgbm, model_xgb, model_rf, scaler

# === 6. DETAYLI BACKTEST RAPORU ===

def plot_pnl_curve(pnl_series: pd.Series, kelly_pct: float, sharpe: float, max_dd: float):
    """P&L Eğrisi ve Drawdown Grafiği Çizer."""
    plt.figure(figsize=(16, 10))
    
    # 1. P&L Eğrisi
    ax1 = plt.subplot(2, 1, 1)
    cumulative_pnl = pnl_series.cumsum()
    cumulative_pnl.plot(ax=ax1, label='Kümülatif PnL (R-birimi)', color='green')
    ax1.set_title(
        f'v38 Strateji Backtest P&L Eğrisi\n'
        f'Kelly Criterion: {kelly_pct:.2f}% | Yıllık Sharpe: {sharpe:.2f} | Max Drawdown: {max_dd:.2f} R',
        fontsize=16
    )
    ax1.set_ylabel('Kümülatif R (Risk Birimi)')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Drawdown Grafiği
    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    peak = cumulative_pnl.expanding(min_periods=1).max()
    drawdown = (cumulative_pnl - peak)
    drawdown.plot(ax=ax2, label='Drawdown', color='red', kind='area', alpha=0.3)
    ax2.set_title('Drawdown Grafiği (R-birimi)', fontsize=14)
    ax2.set_ylabel('Drawdown (R)')
    ax2.set_xlabel('İşlem Sayısı')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    report_file = "v38_backtest_pnl_report.png"
    plt.savefig(report_file)
    logger.info(f"Backtest P&L Raporu kaydedildi: {report_file}")
    plt.show()

def run_detailed_backtest(X_test_df: pd.DataFrame, y_test: pd.Series, 
                          model_lgbm, model_xgb, model_rf, scaler):
    """
    'strategy_engine.py' (v38) filtrelerini kullanarak detaylı bir backtest yapar.
    """
    logger.info("\n" + "="*80)
    logger.info(" === DETAYLI BACKTEST RAPORU (v38 Simülasyonu) === ")
    logger.info("="*80)
    
    # Adım 1: Test verisini ölçekle
    X_test_scaled = scaler.transform(X_test_df)
    
    # Adım 2: Ensemble (Topluluk) Tahminleri (strategy_engine.py'deki gibi) - OPTİMİZE
    logger.info("Ensemble tahminleri (3 model - Weighted Voting) hesaplanıyor...")
    proba_xgb = model_xgb.predict_proba(X_test_scaled)
    proba_lgbm = model_lgbm.predict_proba(X_test_scaled)
    proba_rf = model_rf.predict_proba(X_test_scaled)
    
    # RF modeli bazen 3 sınıfı da görmezse (örn: sadece 0 ve 1)
    if proba_rf.shape[1] < 3:
        logger.warning(f"RF Modeli eksik sınıf tahmini yaptı (Shape: {proba_rf.shape}). 3 sınıfa genişletiliyor.")
        new_proba_rf = np.zeros((proba_rf.shape[0], 3))
        for idx, class_label in enumerate(model_rf.classes_):
            if class_label in [0, 1, 2]:
                new_proba_rf[:, class_label] = proba_rf[:, idx]
        proba_rf = new_proba_rf

    # Weighted Voting (LightGBM ve XGBoost'a daha fazla ağırlık - daha iyi performans)
    weights = np.array([0.4, 0.4, 0.2])  # LGBM, XGB, RF
    avg_proba = (weights[0] * proba_lgbm + weights[1] * proba_xgb + weights[2] * proba_rf)
    
    predictions = np.argmax(avg_proba, axis=1)
    confidence = np.max(avg_proba, axis=1)
    
    # Adım 3: İşlem DataFrame'i oluştur
    trades_df = X_test_df.copy()
    trades_df['prediction'] = predictions
    trades_df['confidence'] = confidence
    trades_df['y_true'] = y_test
    
    logger.info(f"Filtresiz Toplam Sinyal Sayısı (Test Seti): {len(trades_df[trades_df['prediction'] != 0])}")

    # Adım 4: strategy_engine.py (v38) FİLTRELERİNİ UYGULA
    
    # Filtre 0: NÖTR (0) sinyalleri atla
    filtered_trades = trades_df[trades_df['prediction'] != 0].copy()
    
    # Filtre 1: Minimum Güven
    filtered_trades = filtered_trades[filtered_trades['confidence'] >= BACKTEST_MIN_CONFIDENCE]
    
    # Filtre 5: RSI Güvenlik Kilidi
    buy_signals = filtered_trades[filtered_trades['prediction'] == 1]
    sell_signals = filtered_trades[filtered_trades['prediction'] == 2]
    
    buy_signals_filtered = buy_signals[buy_signals['rsi_14'] < BACKTEST_REVERSAL_RSI_HIGH]
    sell_signals_filtered = sell_signals[sell_signals['rsi_14'] > BACKTEST_REVERSAL_RSI_LOW]
    
    filtered_trades = pd.concat([buy_signals_filtered, sell_signals_filtered])
    
    # Filtre 6: Volatilite Kilidi
    filtered_trades = filtered_trades[filtered_trades['atr_pct'] <= BACKTEST_MAX_ATR_PERCENT]
    
    logger.info(f"FİLTRELENMİŞ Toplam İşlem Sayısı: {len(filtered_trades)}")
    
    if len(filtered_trades) == 0:
        logger.error("Tüm sinyaller filtreler tarafından VETO edildi. Backtest yapılamıyor.")
        return

    # Adım 5: P&L ve Metrikleri Hesapla
    # Strateji 1:1 R/R olduğu için:
    # Kazanç (prediction == y_true) = +1 R (Risk Birimi)
    # Kayıp (prediction != y_true) = -1 R (Risk Birimi)
    
    filtered_trades['is_win'] = filtered_trades['prediction'] == filtered_trades['y_true']
    filtered_trades['pnl_R'] = np.where(filtered_trades['is_win'], 1, -1)
    
    # Performans Metrikleri
    total_trades = len(filtered_trades)
    win_rate = filtered_trades['is_win'].mean()
    total_R_pnl = filtered_trades['pnl_R'].sum()
    
    # Kelly Criterion (app.py'deki gibi, R=1.0)
    R_ratio = 1.0 # 1:1 R/R
    W = win_rate
    kelly_pct = (W - ((1 - W) / R_ratio)) * 100
    
    # Sharpe Ratio (Yıllık)
    # 5 dakikalık barlar: (24*60/5) = 288 bar/gün. 288 * 252 (iş günü) = 72576
    annualization_factor = np.sqrt(72576) 
    sharpe_ratio = (filtered_trades['pnl_R'].mean() / filtered_trades['pnl_R'].std()) * annualization_factor
    
    # Max Drawdown
    cumulative_pnl = filtered_trades['pnl_R'].cumsum()
    peak = cumulative_pnl.expanding(min_periods=1).max()
    drawdown = (cumulative_pnl - peak)
    max_drawdown = drawdown.min()

    # Raporu Yazdır
    print("\n" + "-"*80)
    print(" 📊 PERFORMANS METRİKLERİ (v38 FİLTRELERİ UYGULANMIŞ) 📊")
    print("-"*80)
    print(f" Toplam Filtrelenmiş İşlem: {total_trades}")
    print(f" Başarı Oranı (Win Rate): {win_rate: .2%}")
    print(f" Toplam Kâr (R-birimi): {total_R_pnl: .2f} R")
    print(f" Ortalama Kâr (Expectancy): {filtered_trades['pnl_R'].mean(): .4f} R / işlem")
    print(f" Kelly Criterion (Edge): {kelly_pct: .2f} % (Pozitifse kârlı)")
    print(f" Yıllık Sharpe Ratio: {sharpe_ratio: .2f}")
    print(f" Maksimum Drawdown: {max_drawdown: .2f} R")
    print("-"*80)
    
    print("\n 🎯 SINIFLANDIRMA RAPORU (FİLTRELENMİŞ İŞLEMLER) 🎯")
    # Sınıf 1 (BUY) ve 2 (SELL)'ye odaklan
    report = classification_report(
        filtered_trades['y_true'], 
        filtered_trades['prediction'],
        labels=[1, 2],
        target_names=['Sinyal: BUY (1)', 'Sinyal: SELL (2)']
    )
    print(report)
    
    print("\n 🔀 KARIŞIKLIK MATRİSİ (CONFUSION MATRIX) 🔀")
    print("     Tahmin: BUY(1)  |  Tahmin: SELL(2)")
    print_cm = confusion_matrix(
        filtered_trades['y_true'], 
        filtered_trades['prediction'],
        labels=[1, 2]
    )
    print(f"Gerçek: BUY(1)  [ {print_cm[0][0]:<12} | {print_cm[0][1]:<12} ]")
    print(f"Gerçek: SELL(2) [ {print_cm[1][0]:<12} | {print_cm[1][1]:<12} ]")
    print("-"*80)

    # P&L Grafiğini Çiz
    plot_pnl_curve(filtered_trades['pnl_R'].reset_index(drop=True), kelly_pct, sharpe_ratio, max_drawdown)


# === 7. ANA ÇALIŞTIRMA BLOKU ===

if __name__ == "__main__":
    logger.info("🤖 v38 AI Model Eğitim ve Backtest Betiği Başlatıldı.")
    
    # Adım 1 & 2: Veri Çek
    all_data = get_all_training_data()
    
    if "BTCUSDT" not in all_data:
        logger.error("BTCUSDT verisi çekilemedi. Eğitim durduruldu.")
        exit(1)
        
    # Adım 3 & 4: Özellik Mühendisliği ve Etiketleme
    master_df = create_master_dataframe(all_data)
    
    if master_df.empty:
        logger.error("Özellik seti oluşturulamadı. Eğitim durduruldu.")
        exit(1)
        
    # X (Özellikler) ve y (Target) Ayırma
    X = master_df[FEATURE_NAMES]
    y = master_df['target']
    
    # Adım 5: Modelleri Eğit ve Kaydet
    try:
        X_test, y_test, m_lgbm, m_xgb, m_rf, m_scaler = train_and_save_models(X, y)
        
        # Adım 6: Detaylı Backtest Raporu
        run_detailed_backtest(X_test, y_test, m_lgbm, m_xgb, m_rf, m_scaler)
        
        logger.info("\n✅ EĞİTİM VE BACKTEST BAŞARIYLA TAMAMLANDI.")
        logger.info(f"Gerekli dosyalar ({MODEL_LGBM_FILE}, {MODEL_XGB_FILE}, {MODEL_RF_FILE}, {SCALER_FILE}) oluşturuldu.")
        
    except Exception as e:
        logger.exception(f"Ana eğitim hattında kritik hata: {e}")