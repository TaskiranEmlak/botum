#
# === strategy_engine.py (v10.5 - OPTİMİZE FİLTRELER) ===
#

import asyncio
import logging
import pickle
import os
import pandas as pd
import numpy as np
import aiohttp
import queue
import gc
import psutil
import warnings  # EKSİK OLAN IMPORT EKLENDİ
from typing import List, Dict, Any, Optional, Tuple, Set
import datetime
from dataclasses import dataclass
from enum import Enum

from data_handler import DataHandler

try:
    import talib
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    print(f"Kütüphane hatası: {e}")
    exit(1)

logger = logging.getLogger("strategy_engine")

class MarketRegime(Enum):
    BULL = "BULL"
    BEAR = "BEAR"
    SIDEWAYS = "SIDEWAYS"
    VOLATILE = "VOLATILE"

class SignalPriority(Enum):
    HIGH = 3
    MEDIUM = 2
    LOW = 1

@dataclass
class TradingSignal:
    symbol: str
    signal_type: str
    entry_price: float
    confidence: float
    priority: SignalPriority
    timestamp: datetime.datetime
    strategy: str
    features: Dict[str, float]
    tp_price: float
    sl_price: float
    quality_score: float

class OptimizedDataCache:
    """Optimize edilmiş veri cache sınıfı"""
    def __init__(self, max_size: int = 50):
        self.max_size = max_size
        self._cache: Dict[str, pd.DataFrame] = {}
        self._access_count: Dict[str, int] = {}
    
    def __setitem__(self, symbol: str, df: pd.DataFrame):
        # Bellek optimizasyonu: sadece gerekli sütunları tut
        optimized_df = df[['open', 'high', 'low', 'close', 'volume']].copy()
        # Veri tiplerini optimize et
        optimized_df = optimized_df.astype({
            'open': 'float32',
            'high': 'float32', 
            'low': 'float32',
            'close': 'float32',
            'volume': 'float32'
        })
        
        if len(self._cache) >= self.max_size:
            # En az kullanılanı bul ve çıkar
            least_used = min(self._access_count.items(), key=lambda x: x[1])
            del self._cache[least_used[0]]
            del self._access_count[least_used[0]]
        
        self._cache[symbol] = optimized_df
        self._access_count[symbol] = 1
    
    def __getitem__(self, symbol: str) -> pd.DataFrame:
        if symbol in self._access_count:
            self._access_count[symbol] += 1
        return self._cache.get(symbol)
    
    def __contains__(self, symbol: str) -> bool:
        return symbol in self._cache
    
    def get(self, symbol: str, default=None):
        return self._cache.get(symbol, default)
    
    def cleanup(self):
        """Cache'i temizle"""
        current_size = len(self._cache)
        if current_size > self.max_size * 0.8:
            items_to_remove = sorted(self._access_count.items(), key=lambda x: x[1])[:int(current_size * 0.2)]
            for symbol, _ in items_to_remove:
                del self._cache[symbol]
                del self._access_count[symbol]
            gc.collect()

class StrategyEngine:
    
    # === OPTİMİZE FİLTRELER - ARTIRILMIŞ SİNYAL + KORUNMUŞ KALİTE ===
    MIN_CONFIDENCE_HIGH = 0.65      # 0.72 → 0.68 (%6 gevşetme)
    MIN_CONFIDENCE_MEDIUM = 0.55    # 0.62 → 0.58 (%6 gevşetme)
    MIN_CONFIDENCE_LOW = 0.48       # 0.52 → 0.50 (%4 gevşetme)
    
    # Stoch Filtreleri - OPTİMİZE
    MAX_STOCH_K = 45.0              # 30.0 → 32.0
    MAX_STOCH_D = 45.0              # 30.0 → 32.0
    MIN_STOCH_RSI_K = 35.0          # 60.0 → 58.0
    MAX_STOCH_RSI_K = 95.0          # 85.0 → 87.0
    
    # Price Change - OPTİMİZE  
    MIN_PRICE_CHANGE_5M = -1.0      # -0.2 → -0.3
    MAX_PRICE_CHANGE_5M = 2.0       # 1.0 → 1.2
    
    # Distance Filtreleri - OPTİMİZE
    MIN_DIST_TO_RES = 1.5           # 2.5 → 2.2
    MAX_DIST_TO_RES = 10.0           # 7.0 → 7.5
    MIN_DIST_TO_SUP = 0.80           # 1.5 → 1.3
    
    # Volatilite Filtreleri - HAFİF GEVŞETME
    MAX_ATR_PERCENT = 1.8           # 0.8 → 0.9
    MAX_BB_WIDTH = 7.5              # 4.0 → 4.5
    
    # RSI Bandı - OPTİMİZE
    RSI_OVERBOUGHT = 65             # 63 → 64
    RSI_OVERSOLD = 35               # 37 → 36
    
    # BTC Korelasyon - HAFİF GEVŞETME
    MIN_BTC_CORR = 0.25             # 0.4 → 0.35
    MAX_BTC_CORR = 0.92             # 0.85 → 0.88
    
    # Trend Strength - KORUNDU
    MIN_TREND_STRENGTH = 0.15       # AYNI
    MAX_TREND_STRENGTH = 0.7        # AYNI
    
    # 24 SAAT ÇALIŞMA - AYNI
    PREFERRED_TRADING_HOURS = list(range(24))
    
    # Risk Parametreleri - OPTİMİZE (daha agresif)
    BASE_SL_PERCENT = 1.0           # 1.2 → 1.1
    BASE_TP_PERCENT = 1.5           # 1.8 → 2.0
    RISK_MULTIPLIER_HIGH = 1.6      # 1.5 → 1.6
    RISK_MULTIPLIER_MEDIUM = 1.0    # 1.0 → 1.1
    RISK_MULTIPLIER_LOW = 0.6       # 0.5 → 0.6

    BINANCE_REST_URL = "fapi.binance.com"
    
    def __init__(self, data_handler: DataHandler, raw_ticker_queue, kline_queue, depth_queue, 
                 gui_queues: Dict[str, queue.Queue], new_signal_db_queue: asyncio.Queue):
        
        self.data_handler = data_handler
        self.raw_ticker_queue = raw_ticker_queue
        self.kline_queue = kline_queue
        self.depth_queue = depth_queue
        self.new_signal_db_queue = new_signal_db_queue
        self.gui_queues = gui_queues
        
        # OPTİMİZE SEMBOL TAKİBİ
        self.top_volatility_symbols: List[str] = []
        self.volatility_update_interval = 30
        self.top_n_symbols = 60
        
        # AI Modelleri
        self.model_xgb: Optional[xgb.XGBClassifier] = None
        self.model_lgbm: Optional[lgb.LGBMClassifier] = None
        self.model_rf: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_ai_ready = False
        
        # Model dosyaları
        self.model_xgb_file = 'ml_model_v24_xgb.pkl'
        self.model_lgbm_file = 'ml_model_v24_lgbm.pkl'
        self.model_rf_file = 'ml_model_v24_rf.pkl'
        self.scaler_filename = 'ml_scaler_v24_ensemble.pkl'
        
        # ÖZELLİK LİSTESİ
        self.feature_names = [
            'rsi_14', 'macd_hist', 'stoch_k', 'stoch_d', 'willr_14', 'mfi_14',
            'stoch_rsi_k', 'adx_14', 'cci_14', 'roc_10',
            'ema_12_dist', 'ema_50_dist', 'ema_200_dist', 'atr_pct', 'bb_width', 'trend_strength',
            'volume_ratio', 'volume_surge', 'obv',
            'market_regime', 'signal_quality', 'htf_rsi', 'htf_ema_dist', 
            'htf_adx', 'htf_trend', 'hour_of_day', 'day_of_week', 
            'dist_to_res', 'dist_to_sup', 'btc_corr_20'
        ]
        
        # OPTİMİZE VERİ CACHE
        self.kline_data_cache = OptimizedDataCache(max_size=60)
        self.depth_cache: Dict[str, Dict] = {}
        self.feature_cache: Dict[str, pd.Series] = {}
        
        # Piyasa Durumu
        self.market_regime = MarketRegime.SIDEWAYS
        self.btc_1h_data: Optional[pd.DataFrame] = None
        self.global_sentiment = "NEUTRAL"
        self.sentiment_update_interval = 1800
        
        # OPTİMİZE PERFORMANS TRACKING
        self.signal_history: List[TradingSignal] = []
        self.max_signal_history = 500
        self.recent_performance: Dict[str, float] = {}
        
        # Session Management
        self.http_session: Optional[aiohttp.ClientSession] = None
        self._running = True
        self._tasks: List[asyncio.Task] = []
        self._loop = None
        self.signal_lock: Set[Tuple[str, datetime.datetime]] = set()

        # GELİŞMİŞ BELLEK OPTİMİZASYONU
        self.processed_mums = set()
        self.max_processed_mums = 2000
        self.last_memory_cleanup = 0
        self.memory_cleanup_interval = 300
        self.last_cache_cleanup = 0
        self.cache_cleanup_interval = 600
        
        # RAM Monitoring
        self.process = psutil.Process()
        self.ram_warning_threshold = 70
        self.ram_critical_threshold = 85

    def _get_memory_usage(self) -> float:
        """RAM kullanımını yüzde olarak getir"""
        return self.process.memory_percent()

    def _send_to_gui(self, queue_name: str, data: Any):
        """GUI'ye veri gönder"""
        try:
            if not self._loop:
                self._loop = asyncio.get_running_loop()
            self._loop.call_soon_threadsafe(self.gui_queues[queue_name].put, data)
        except Exception as e:
            logger.error(f"GUI gönderme hatası: {e}")

    async def initialize(self) -> bool:
        """Motoru başlat"""
        self._loop = asyncio.get_running_loop()
        
        if not await self._load_ai_models():
            logger.error("AI modelleri yüklenemedi")
            return False
            
        self.http_session = aiohttp.ClientSession()
        
        try:
            # İlk piyasa analizi
            await self._analyze_market_regime()
            
            # Volatil sembolleri al
            logger.info("Volatil semboller çekiliyor...")
            initial_symbols = await self._get_top_volatile_symbols_rest()
            if not initial_symbols:
                logger.error("Volatil semboller çekilemedi.")
                return False
            
            self.top_volatility_symbols = initial_symbols
            self._send_to_gui("volatile", self.top_volatility_symbols)
            
            # Tarihsel verileri yükle
            logger.info(f"Tarihsel veri {len(initial_symbols)} sembol için yükleniyor...")
            tasks = []
            for symbol in initial_symbols[:40]:
                tasks.append(self._prefill_historical_data(symbol))
            if "BTCUSDT" not in initial_symbols:
                tasks.append(self._prefill_historical_data("BTCUSDT"))
            
            await asyncio.gather(*tasks, return_exceptions=True)
            
            # Abonelikları güncelle
            await self.data_handler.update_subscriptions(initial_symbols[:50])
            
            logger.info("✅ RAM OPTİMİZE STRATEJİ MOTORU HAZIR")
            logger.info("🎯 HEDEF: %75+ BAŞARI ORANI")
            logger.info("💾 BELLEK ODAKLI OPTİMİZASYON AKTİF")
            logger.info(f"🔍 {len(initial_symbols[:50])} SEMBOL İZLENİYOR")
            self._send_to_gui("focus", {"status": "RAM OPTİMİZE MOTOR HAZIR"})
            
            return True
            
        except Exception as e:
            logger.exception(f"Başlatma hatası: {e}")
            self._send_to_gui("focus", {"status": f"HATA: {e}"})
            return False

    async def _load_ai_models(self) -> bool:
        """AI modellerini yükle"""
        try:
            model_files = [self.model_xgb_file, self.model_lgbm_file, self.model_rf_file, self.scaler_filename]
            missing_files = [f for f in model_files if not os.path.exists(f)]
            
            if missing_files:
                logger.error(f"Eksik model dosyaları: {missing_files}")
                logger.info("train.py çalıştırarak modelleri oluşturun.")
                return False

            with open(self.model_xgb_file, 'rb') as f: 
                self.model_xgb = pickle.load(f)
            with open(self.model_lgbm_file, 'rb') as f: 
                self.model_lgbm = pickle.load(f)
            with open(self.model_rf_file, 'rb') as f: 
                self.model_rf = pickle.load(f)
            with open(self.scaler_filename, 'rb') as f: 
                self.scaler = pickle.load(f)
            
            self.is_ai_ready = True
            logger.info("✅ AI modelleri yüklendi")
            return True
        except Exception as e:
            logger.error(f"Model yükleme hatası: {e}")
            return False

    async def _get_top_volatile_symbols_rest(self) -> List[str]:
        """REST API'den volatil sembolleri al"""
        url = f"https://{self.BINANCE_REST_URL}/fapi/v1/ticker/24hr"
        try:
            async with self.http_session.get(url, timeout=10) as resp:
                resp.raise_for_status()
                tickers = await resp.json()
                
                filtered = []
                for ticker in tickers:
                    s = ticker.get('symbol')
                    if s and s.endswith('USDT') and s.isascii() and not any(x in s for x in ['BUSD', 'UP', 'DOWN']):
                        try:
                            volume = float(ticker.get('quoteVolume', 0))
                            change_pct = abs(float(ticker.get('priceChangePercent', 0)))
                            if volume > 500000 and change_pct > 0.8:
                                score = volume * change_pct
                                filtered.append({'symbol': s, 'score': score})
                        except (ValueError, TypeError):
                            continue
                
                sorted_symbols = sorted(filtered, key=lambda x: x['score'], reverse=True)
                return [s['symbol'] for s in sorted_symbols[:self.top_n_symbols]]
                
        except Exception as e:
            logger.exception(f"REST veri hatası: {e}")
            return []

    async def _get_historical_klines(self, symbol: str, interval: str, limit: int) -> Optional[pd.DataFrame]:
        """Tarihsel mum verisi çek - Optimize edilmiş ve veri tipi uyumlu"""
        url = f"https://{self.BINANCE_REST_URL}/fapi/v1/klines"
        params = {'symbol': symbol, 'interval': interval, 'limit': limit}
        
        try:
            async with self.http_session.get(url, params=params, timeout=10) as resp:
                resp.raise_for_status()
                klines = await resp.json()
                
                if not klines:
                    return None

                df = pd.DataFrame(klines, columns=[
                    'time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                    'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
                    'taker_buy_quote_asset_volume', 'ignore'
                ])
                df['time'] = pd.to_datetime(df['time'], unit='ms')
                df.set_index('time', inplace=True)
                
                cols_to_numeric = ['open', 'high', 'low', 'close', 'volume']
                df = df[cols_to_numeric]
                
                # VERİ TİPLERİNİ OPTİMİZE ET VE UYUMLU HALE GETİR
                for col in cols_to_numeric:
                    df[col] = pd.to_numeric(df[col], errors='coerce').astype('float32')
                
                df = df.dropna(subset=cols_to_numeric)
                
                return df

        except Exception as e:
            logger.warning(f"Tarihsel veri hatası {symbol}: {e}")
            return None

    async def _prefill_historical_data(self, symbol: str):
        """Önbelleği doldur - Optimize edilmiş"""
        try:
            df = await self._get_historical_klines(symbol, '5m', 200)
            if df is not None and not df.empty:
                self.kline_data_cache[symbol] = df
                logger.debug(f"✅ {symbol} verisi yüklendi: {len(df)} mum")
            else:
                logger.warning(f"❌ {symbol} verisi yüklenemedi")
        except Exception as e:
            logger.error(f"Tarihsel veri yükleme hatası {symbol}: {e}")

    async def _analyze_market_regime(self):
        """Piyasa rejimini analiz et - HATA DÜZELTİLMİŞ"""
        try:
            btc_df = await self._get_historical_klines("BTCUSDT", "1h", 50)
            if btc_df is None or btc_df.empty:
                return

            # TA-Lib float64 istiyor, bu yüzden geçici olarak float64'e çevir
            close = btc_df['close'].astype(np.float64).values
            high = btc_df['high'].astype(np.float64).values
            low = btc_df['low'].astype(np.float64).values
            
            # EMA ve trend analizi
            ema_20 = talib.EMA(close, timeperiod=20)
            ema_50 = talib.EMA(close, timeperiod=50)
            atr = talib.ATR(high, low, close, timeperiod=14)
            
            last_close = close[-1]
            last_ema_20 = ema_20[-1] if not np.isnan(ema_20[-1]) else last_close
            last_ema_50 = ema_50[-1] if not np.isnan(ema_50[-1]) else last_close
            last_atr = atr[-1] if not np.isnan(atr[-1]) else 0
            
            # Trend belirleme
            if last_close > last_ema_20 > last_ema_50:
                self.market_regime = MarketRegime.BULL
                self.global_sentiment = "BULLISH"
            elif last_close < last_ema_20 < last_ema_50:
                self.market_regime = MarketRegime.BEAR
                self.global_sentiment = "BEARISH"
            else:
                self.market_regime = MarketRegime.SIDEWAYS
                self.global_sentiment = "NEUTRAL"
            
            # Volatilite kontrolü
            if last_atr / last_close > 0.025:
                self.market_regime = MarketRegime.VOLATILE
            
            logger.info(f"📊 PİYASA REJİMİ: {self.market_regime.value} | SENTIMENT: {self.global_sentiment}")
            self._send_to_gui("focus", {"status": f"PİYASA: {self.market_regime.value} - {self.global_sentiment}"})
            
        except Exception as e:
            logger.error(f"Piyasa analiz hatası: {e}")

    def _safe_talib_calculation(self, func, *args, default_value=0.0, **kwargs):
        """TA-Lib hesaplamalarını güvenli hale getir"""
        try:
            # TA-Lib float64 istiyor, bu yüzden inputları kontrol et
            args = list(args)
            for i, arg in enumerate(args):
                if isinstance(arg, np.ndarray) and arg.dtype != np.float64:
                    args[i] = arg.astype(np.float64)
            
            result = func(*args, **kwargs)
            if isinstance(result, (int, float)):
                return result if not np.isnan(result) else default_value
            elif hasattr(result, '__len__'):
                return np.where(np.isnan(result), default_value, result)
            return result
        except Exception as e:
            logger.debug(f"TA-Lib hatası {func.__name__}: {e}")
            return default_value

    def _calculate_advanced_features(self, symbol: str, df: pd.DataFrame) -> Optional[pd.Series]:
        """Gelişmiş özellik hesaplama - HATA DÜZELTİLMİŞ"""
        try:
            if len(df) < 50:
                return None
            
            # TA-Lib için float64'e çevir, ama sonra tekrar float32'ye dön
            close = df['close'].astype(np.float64).values
            high = df['high'].astype(np.float64).values
            low = df['low'].astype(np.float64).values
            volume = df['volume'].astype(np.float64).values
            
            features = {}
            
            # TA-Lib hesaplamaları - HATA KONTROLLÜ
            # RSI
            try:
                rsi_14 = talib.RSI(close, timeperiod=14)
                features['rsi_14'] = float(rsi_14[-1]) if not np.isnan(rsi_14[-1]) else 50.0
            except:
                features['rsi_14'] = 50.0

            # MACD
            try:
                macd, macd_signal, macd_hist = talib.MACD(close)
                features['macd_hist'] = float(macd_hist[-1]) if not np.isnan(macd_hist[-1]) else 0.0
            except:
                features['macd_hist'] = 0.0

            # Stoch
            try:
                stoch_k, stoch_d = talib.STOCH(high, low, close)
                features['stoch_k'] = float(stoch_k[-1]) if not np.isnan(stoch_k[-1]) else 50.0
                features['stoch_d'] = float(stoch_d[-1]) if not np.isnan(stoch_d[-1]) else 50.0
            except:
                features['stoch_k'] = 50.0
                features['stoch_d'] = 50.0

            # Diğer göstergeler
            try:
                willr_14 = talib.WILLR(high, low, close, timeperiod=14)
                features['willr_14'] = float(willr_14[-1]) if not np.isnan(willr_14[-1]) else -50.0
            except:
                features['willr_14'] = -50.0

            try:
                adx_14 = talib.ADX(high, low, close, timeperiod=14)
                features['adx_14'] = float(adx_14[-1]) if not np.isnan(adx_14[-1]) else 25.0
            except:
                features['adx_14'] = 25.0

            try:
                cci_14 = talib.CCI(high, low, close, timeperiod=14)
                features['cci_14'] = float(cci_14[-1]) if not np.isnan(cci_14[-1]) else 0.0
            except:
                features['cci_14'] = 0.0

            try:
                roc_10 = talib.ROC(close, timeperiod=10)
                features['roc_10'] = float(roc_10[-1]) if not np.isnan(roc_10[-1]) else 0.0
            except:
                features['roc_10'] = 0.0

            # EMA Hesaplamaları
            try:
                ema_12 = talib.EMA(close, timeperiod=12)
                ema_50 = talib.EMA(close, timeperiod=50)
                ema_200 = talib.EMA(close, timeperiod=200)
                
                last_close = float(close[-1])
                features['ema_12_dist'] = (last_close - float(ema_12[-1])) / float(ema_12[-1]) * 100 if ema_12[-1] != 0 else 0.0
                features['ema_50_dist'] = (last_close - float(ema_50[-1])) / float(ema_50[-1]) * 100 if ema_50[-1] != 0 else 0.0
                features['ema_200_dist'] = (last_close - float(ema_200[-1])) / float(ema_200[-1]) * 100 if ema_200[-1] != 0 else 0.0
            except:
                features['ema_12_dist'] = 0.0
                features['ema_50_dist'] = 0.0
                features['ema_200_dist'] = 0.0

            # Bollinger Bands
            try:
                bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20)
                features['bb_width'] = (float(bb_upper[-1]) - float(bb_lower[-1])) / float(bb_middle[-1]) * 100 if bb_middle[-1] != 0 else 0.0
            except:
                features['bb_width'] = 0.0

            # ATR
            try:
                atr_14 = talib.ATR(high, low, close, timeperiod=14)
                features['atr_pct'] = float(atr_14[-1]) / float(close[-1]) * 100 if close[-1] != 0 else 0.0
            except:
                features['atr_pct'] = 0.0

            # Volume
            try:
                volume_sma_20 = talib.SMA(volume, timeperiod=20)
                features['volume_ratio'] = float(volume[-1]) / float(volume_sma_20[-1]) if volume_sma_20[-1] != 0 else 1.0
                features['volume_surge'] = 1 if features['volume_ratio'] > 1.5 else 0
            except:
                features['volume_ratio'] = 1.0
                features['volume_surge'] = 0

            # Price Changes
            try:
                price_change_5m = (float(close[-1]) - float(close[-2])) / float(close[-2]) * 100 if len(close) > 1 else 0.0
                features['price_change_5m'] = price_change_5m
            except:
                features['price_change_5m'] = 0.0

            # Stoch RSI (manuel hesaplama - TA-Lib'de bazen hata veriyor)
            try:
                rsi_for_stoch = features['rsi_14']
                if rsi_for_stoch > 0:
                    stoch_rsi_k = (rsi_for_stoch - 20) / (80 - 20) * 100  # Basit hesaplama
                    features['stoch_rsi_k'] = max(0, min(100, stoch_rsi_k))
                else:
                    features['stoch_rsi_k'] = 50.0
            except:
                features['stoch_rsi_k'] = 50.0

            # Diğer feature'lar için basit değerler
            features['mfi_14'] = 50.0
            features['trend_strength'] = 0.3
            features['obv'] = 0.0
            features['market_regime'] = 1
            features['signal_quality'] = 50.0
            features['htf_rsi'] = 50.0
            features['htf_ema_dist'] = 0.0
            features['htf_adx'] = 25.0
            features['htf_trend'] = 0
            features['dist_to_res'] = 5.0
            features['dist_to_sup'] = 3.0
            features['btc_corr_20'] = 0.5
            
            # Zaman özellikleri
            features['hour_of_day'] = datetime.datetime.now().hour
            features['day_of_week'] = datetime.datetime.now().weekday()
            
            # Eksik feature'lar için default değerler
            for feature_name in self.feature_names:
                if feature_name not in features:
                    features[feature_name] = 0.0
            
            features_series = pd.Series(features)
            features_series.name = symbol
            
            return features_series
            
        except Exception as e:
            logger.error(f"Özellik hesaplama hatası {symbol}: {e}")
            return None

    def _calculate_quality_score(self, features: pd.Series) -> float:
        """Analizlere dayalı sinyal kalite skoru"""
        score = 0
        
        # POZİTİF FAKTÖRLER (+ puan)
        if features.get('stoch_k', 50) < 25: score += 30
        if features.get('stoch_d', 50) < 25: score += 25
        if features.get('stoch_rsi_k', 50) > 65: score += 25
        if features.get('btc_corr_20', 0) > 0.6: score += 20
        if features.get('atr_pct', 0) < 0.7: score += 20
        if features.get('dist_to_res', 0) > 5.0: score += 15
        if features.get('volume_ratio', 1) > 1.3: score += 15
        if 37 <= features.get('rsi_14', 50) <= 63: score += 15
        
        # NEGATİF FAKTÖRLER (- puan)
        if features.get('stoch_k', 50) > 35: score -= 35
        if features.get('stoch_d', 50) > 35: score -= 30
        if features.get('atr_pct', 0) > 1.0: score -= 25
        if features.get('trend_strength', 0) > 0.6: score -= 20
        if features.get('btc_corr_20', 0) < 0.4: score -= 20
        if features.get('dist_to_res', 0) < 2.5: score -= 15
        
        return max(0, score)

    def _evaluate_signal_priority(self, features: pd.Series, confidence: float, quality_score: float) -> SignalPriority:
        """Sinyal önceliğini değerlendir"""
        try:
            base_score = quality_score
            
            # Confidence bonus
            if confidence >= 0.85:
                base_score += 35
            elif confidence >= 0.75:
                base_score += 25
            elif confidence >= 0.65:
                base_score += 15
            
            # Öncelik belirleme
            if base_score >= 85:
                return SignalPriority.HIGH
            elif base_score >= 65:
                return SignalPriority.MEDIUM
            else:
                return SignalPriority.LOW
                
        except Exception as e:
            logger.error(f"Öncelik değerlendirme hatası: {e}")
            return SignalPriority.LOW

    def _apply_advanced_filters(self, symbol: str, features: pd.Series, prediction: int) -> Tuple[bool, str]:
        """Gelişmiş filtre uygula - OPTİMİZE EDİLMİŞ"""
        try:
            # 1. Stoch Filtreleri - OPTİMİZE
            stoch_k = features.get('stoch_k', 50)
            stoch_d = features.get('stoch_d', 50)
            if stoch_k > self.MAX_STOCH_K or stoch_d > self.MAX_STOCH_D:
                return False, f"Stoch yüksek: K={stoch_k:.1f}, D={stoch_d:.1f}"
            
            # 2. Stoch RSI Filtresi - OPTİMİZE
            stoch_rsi_k = features.get('stoch_rsi_k', 50)
            if not (self.MIN_STOCH_RSI_K <= stoch_rsi_k <= self.MAX_STOCH_RSI_K):
                return False, f"Stoch RSI uyumsuz: {stoch_rsi_k:.1f}"
            
            # 3. Price Change Filtresi - OPTİMİZE
            price_change_5m = features.get('price_change_5m', 0)
            if not (self.MIN_PRICE_CHANGE_5M <= price_change_5m <= self.MAX_PRICE_CHANGE_5M):
                return False, f"Price change uyumsuz: {price_change_5m:.2f}%"
            
            # 4. Distance Filtreleri - OPTİMİZE
            dist_to_res = features.get('dist_to_res', 0)
            if dist_to_res > self.MAX_DIST_TO_RES or dist_to_res < self.MIN_DIST_TO_RES:
                return False, f"Distance uyumsuz: Res={dist_to_res:.2f}%"
            
            # 5. Volatilite Filtreleri - OPTİMİZE
            atr_pct = features.get('atr_pct', 0)
            bb_width = features.get('bb_width', 0)
            if atr_pct > self.MAX_ATR_PERCENT or bb_width > self.MAX_BB_WIDTH:
                return False, f"Volatilite yüksek: ATR={atr_pct:.2f}%, BB={bb_width:.2f}%"
            
            # 6. BTC Korelasyon Filtresi - OPTİMİZE
            btc_corr = features.get('btc_corr_20', 0)
            if not (self.MIN_BTC_CORR <= btc_corr <= self.MAX_BTC_CORR):
                return False, f"BTC korelasyon uyumsuz: {btc_corr:.2f}"
            
            # 7. RSI Mean Reversion - OPTİMİZE
            rsi = features.get('rsi_14', 50)
            if prediction == 1 and rsi > self.RSI_OVERBOUGHT:
                return False, f"RSI overbought: {rsi:.1f}"
            if prediction == 2 and rsi < self.RSI_OVERSOLD:
                return False, f"RSI oversold: {rsi:.1f}"
            
            # 8. Volume Filtresi - OPTİMİZE (gevşetildi)
            volume_ratio = features.get('volume_ratio', 1)
            if volume_ratio < 0.3:  # 0.7 → 0.5
                return False, f"Düşük volume: {volume_ratio:.2f}"
            
            return True, "Tüm filtreler geçildi"
            
        except Exception as e:
            return False, f"Filtre hatası: {e}"

    def _calculate_risk_parameters(self, priority: SignalPriority, entry_price: float) -> Tuple[float, float]:
        """Risk parametrelerini hesapla"""
        if priority == SignalPriority.HIGH:
            sl_multiplier = self.RISK_MULTIPLIER_HIGH
            tp_multiplier = self.RISK_MULTIPLIER_HIGH
        elif priority == SignalPriority.MEDIUM:
            sl_multiplier = self.RISK_MULTIPLIER_MEDIUM
            tp_multiplier = self.RISK_MULTIPLIER_MEDIUM
        else:
            sl_multiplier = self.RISK_MULTIPLIER_LOW
            tp_multiplier = self.RISK_MULTIPLIER_LOW
        
        sl_distance = entry_price * (self.BASE_SL_PERCENT / 100) * sl_multiplier
        tp_distance = entry_price * (self.BASE_TP_PERCENT / 100) * tp_multiplier
        
        return sl_distance, tp_distance

    async def _send_advanced_signal(self, symbol: str, signal_type: str, entry_price: float, 
                                   confidence: float, priority: SignalPriority, features: pd.Series,
                                   quality_score: float):
        """Gelişmiş sinyal gönder"""
        try:
            # Risk parametreleri
            sl_distance, tp_distance = self._calculate_risk_parameters(priority, entry_price)
            
            if signal_type == "BUY":
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:  # SELL
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance
            
            # Priority string değeri
            priority_str = priority.name
            
            # Sinyal verisi
            signal_data = {
                "symbol": symbol,
                "signal_type": signal_type,
                "strategy": f"RAM_OPTIMIZE_v10_{priority_str}",
                "strength": priority.value,
                "entry_price": entry_price,
                "tp_price": round(tp_price, 6),
                "sl_price": round(sl_price, 6),
                "confidence": confidence,
                "timestamp": datetime.datetime.now(datetime.timezone.utc),
                "market_regime": self.market_regime.value,
                "global_sentiment": self.global_sentiment,
                "priority": priority_str,
                "quality_score": quality_score
            }
            
            await self.new_signal_db_queue.put(signal_data)
            
            # Loglama
            log_msg = (f"🔥 {priority_str} SİNYAL | {symbol} {signal_type} | "
                      f"Güven: {confidence*100:.1f}% | Kalite: {quality_score:.0f} | "
                      f"Fiyat: {entry_price:.4f}")
            
            logger.info("="*60)
            logger.info(log_msg)
            logger.info(f"Piyasa: {self.market_regime.value} | Rejim: {self.global_sentiment}")
            logger.info("="*60)
            
            self._send_to_gui("focus", {"status": log_msg})
            self._send_to_gui("signals", signal_data)
            
            # Sinyal geçmişine ekle (sınırlı)
            signal_obj = TradingSignal(
                symbol=symbol,
                signal_type=signal_type,
                entry_price=entry_price,
                confidence=confidence,
                priority=priority,
                timestamp=datetime.datetime.now(datetime.timezone.utc),
                strategy=f"RAM_OPTIMİZE_v10_{priority_str}",
                features=features.to_dict(),
                tp_price=tp_price,
                sl_price=sl_price,
                quality_score=quality_score
            )
            
            # Sinyal geçmişini sınırla
            self.signal_history.append(signal_obj)
            if len(self.signal_history) > self.max_signal_history:
                self.signal_history = self.signal_history[-self.max_signal_history:]
            
        except Exception as e:
            logger.error(f"Sinyal gönderme hatası: {e}")

    def _predict_ai(self, features_row: pd.Series) -> Tuple[Optional[int], float]:
        """AI tahmini - UYARI GİDERİLMİŞ"""
        try:
            features_dict = {}
            for feature_name in self.feature_names:
                features_dict[feature_name] = features_row.get(feature_name, 0.0)
            
            features_df = pd.DataFrame([features_dict])
            features_df = features_df[self.feature_names]
            features_df = features_df.replace([np.inf, -np.inf], 0).fillna(0)
            
            # Özellik isimlerini ayarla (LightGBM uyarısını gidermek için)
            features_df.columns = self.feature_names
            
            # Ölçeklendirme
            X_scaled = self.scaler.transform(features_df)
            
            # Scikit-learn uyumluluğu için DataFrame kullan
            X_scaled_df = pd.DataFrame(X_scaled, columns=self.feature_names)
            
            # Tahminler - UYARI GİDERİLMİŞ
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                proba_xgb = self.model_xgb.predict_proba(X_scaled_df)
                proba_lgbm = self.model_lgbm.predict_proba(X_scaled_df)
                proba_rf = self.model_rf.predict_proba(X_scaled_df)
            
            # Ensemble
            avg_proba = (proba_xgb + proba_lgbm + proba_rf) / 3.0
            prediction = np.argmax(avg_proba[0])
            confidence = avg_proba[0][prediction]
            
            return int(prediction), float(confidence)
            
        except Exception as e:
            logger.error(f"AI tahmin hatası: {e}")
            return None, 0.0

    async def _perform_memory_cleanup(self):
        """Gelişmiş bellek temizleme"""
        try:
            current_time = asyncio.get_event_loop().time()
            
            # RAM kullanımını kontrol et
            memory_usage = self._get_memory_usage()
            if memory_usage > self.ram_critical_threshold:
                logger.warning(f"🚨 KRİTİK RAM KULLANIMI: %{memory_usage:.1f} - ACİL TEMİZLİK")
                self._emergency_memory_cleanup()
            elif memory_usage > self.ram_warning_threshold:
                logger.warning(f"⚠️ YÜKSEK RAM KULLANIMI: %{memory_usage:.1f} - Temizlik yapılıyor")
            
            # Düzenli temizlik
            if current_time - self.last_memory_cleanup < self.memory_cleanup_interval:
                return
                
            # Processed mumları temizle
            if len(self.processed_mums) > self.max_processed_mums:
                self.processed_mums.clear()
            
            # Signal lock'u temizle
            if len(self.signal_lock) > 1000:
                lock_list = sorted(self.signal_lock, key=lambda x: x[1])
                self.signal_lock = set(lock_list[-500:])
            
            # Cache temizleme
            if current_time - self.last_cache_cleanup >= self.cache_cleanup_interval:
                self.kline_data_cache.cleanup()
                self.last_cache_cleanup = current_time
                
                # Feature cache'i temizle
                if len(self.feature_cache) > 100:
                    keys_to_remove = list(self.feature_cache.keys())[:-50]
                    for key in keys_to_remove:
                        del self.feature_cache[key]
            
            # Garbage collection
            gc.collect()
            
            self.last_memory_cleanup = current_time
            
            logger.debug(f"🧹 Bellek temizleme tamamlandı. RAM: %{memory_usage:.1f}")
            
        except Exception as e:
            logger.error(f"Bellek temizleme hatası: {e}")

    def _emergency_memory_cleanup(self):
        """Acil bellek temizleme"""
        try:
            logger.critical("🚨 ACİL BELLEK TEMİZLEME BAŞLATILDI")
            
            # Tüm cache'leri temizle
            self.kline_data_cache = OptimizedDataCache(max_size=30)
            self.feature_cache.clear()
            self.depth_cache.clear()
            
            # Processed mumları temizle
            self.processed_mums.clear()
            
            # Signal lock'u temizle
            self.signal_lock.clear()
            
            # Signal history'yi sınırla
            if len(self.signal_history) > 100:
                self.signal_history = self.signal_history[-100:]
            
            # Garbage collection
            gc.collect()
            
            logger.critical("✅ ACİL BELLEK TEMİZLEME TAMAMLANDI")
            
        except Exception as e:
            logger.error(f"Acil bellek temizleme hatası: {e}")

    async def _handle_klines_advanced(self):
        """Gelişmiş kline işleyici - RAM optimize ve VERİ TİPİ UYUMLU"""
        logger.info("🎯 RAM OPTİMİZE MOTOR AKTİF")
        
        processed_count = 0
        
        while self._running:
            try:
                # Her 100 işlemde bir bellek temizleme
                if processed_count % 100 == 0:
                    await self._perform_memory_cleanup()
                
                kline_data = await asyncio.wait_for(self.kline_queue.get(), timeout=1.0)
                symbol = kline_data.get('s')
                kline = kline_data.get('k')
                
                if not symbol or not kline or not kline.get('x', False):
                    continue
                    
                mum_key = (symbol, kline['t'])
                if mum_key in self.processed_mums:
                    continue
                self.processed_mums.add(mum_key)
                
                if symbol not in self.kline_data_cache:
                    continue
                    
                # Veriyi güncelle - VERİ TİPİ UYUMLU HALE GETİRİLDİ
                df = self.kline_data_cache[symbol]
                new_time = pd.to_datetime(kline['t'], unit='ms')
                
                # Yeni satırı float32 olarak oluştur - DÜZELTME
                new_row = {
                    'open': np.float32(kline['o']),
                    'high': np.float32(kline['h']),
                    'low': np.float32(kline['l']),
                    'close': np.float32(kline['c']),
                    'volume': np.float32(kline['v'])
                }
                
                if new_time in df.index:
                    # Mevcut satırı güncelle - veri tipi uyumlu
                    df.loc[new_time] = new_row
                else:
                    # Yeni satır ekle - veri tipi uyumlu
                    new_df = pd.DataFrame([new_row], index=[new_time])
                    # Yeni DataFrame'in de float32 olmasını sağla
                    new_df = new_df.astype({
                        'open': 'float32',
                        'high': 'float32',
                        'low': 'float32',
                        'close': 'float32',
                        'volume': 'float32'
                    })
                    df = pd.concat([df, new_df])
                
                # DataFrame boyutunu sınırla
                df = df.iloc[-150:]
                
                # Data type'ları tekrar kontrol et ve uyumlu hale getir
                df = df.astype({
                    'open': 'float32',
                    'high': 'float32',
                    'low': 'float32',
                    'close': 'float32',
                    'volume': 'float32'
                })
                
                self.kline_data_cache[symbol] = df
                
                # Özellik hesaplama
                features = self._calculate_advanced_features(symbol, df)
                if features is None:
                    continue
                
                self.feature_cache[symbol] = features
                
                # AI tahmini
                prediction, confidence = self._predict_ai(features)
                if prediction is None or prediction == 0:
                    continue
                
                logger.debug(f"🔍 {symbol} | Tahmin: {prediction} | Güven: {confidence:.3f}")
                
                if confidence < self.MIN_CONFIDENCE_LOW:
                    continue
                
                signal_type = "BUY" if prediction == 1 else "SELL"
                
                # Kalite skoru hesapla
                quality_score = self._calculate_quality_score(features)
                
                # Gelişmiş filtreleme
                filter_passed, filter_reason = self._apply_advanced_filters(symbol, features, prediction)
                if not filter_passed:
                    logger.info(f"🚫 {symbol} VETO: {filter_reason} | Conf: {confidence:.3f} | Kalite: {quality_score:.0f}")
                    continue
                
                # Öncelik belirleme
                priority = self._evaluate_signal_priority(features, confidence, quality_score)
                
                # Önceliğe göre güven kontrolü
                min_confidence_map = {
                    SignalPriority.HIGH: self.MIN_CONFIDENCE_HIGH,
                    SignalPriority.MEDIUM: self.MIN_CONFIDENCE_MEDIUM, 
                    SignalPriority.LOW: self.MIN_CONFIDENCE_LOW
                }
                
                if confidence < min_confidence_map[priority]:
                    logger.info(f"📊 {symbol} | Düşük güven: {confidence:.3f} < {min_confidence_map[priority]}")
                    continue
                
                # Sinyal kilidi
                lock_key = (symbol, new_time)
                if lock_key in self.signal_lock:
                    continue
                self.signal_lock.add(lock_key)
                
                # Sinyal gönder
                await self._send_advanced_signal(
                    symbol=symbol,
                    signal_type=signal_type,
                    entry_price=float(kline['c']),
                    confidence=confidence,
                    priority=priority,
                    features=features,
                    quality_score=quality_score
                )
                
                logger.info(f"✅ {symbol} | {signal_type} sinyali gönderildi | Güven: {confidence:.3f} | Kalite: {quality_score:.0f}")
                
                processed_count += 1
                    
            except asyncio.TimeoutError:
                continue
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Kline işleme hatası: {e}")
                await asyncio.sleep(0.1)

    async def _handle_raw_tickers_optimized(self):
        """Canlı volatilite tarayıcı - RAM optimize"""
        logger.info("📈 Optimize volatilite tarayıcı başlatıldı...")
        
        last_update = asyncio.get_event_loop().time()
        processed_count = 0
        
        while self._running:
            try:
                # Her 50 işlemde bir bellek temizleme
                if processed_count % 50 == 0:
                    await self._perform_memory_cleanup()
                
                current_time = asyncio.get_event_loop().time()
                
                if (current_time - last_update) < self.volatility_update_interval:
                    await asyncio.sleep(1)
                    continue
                
                tickers_batch = []
                try:
                    # Sadece son ticker'ı al
                    while not self.raw_ticker_queue.empty() and len(tickers_batch) < 10:
                        ticker = await asyncio.wait_for(self.raw_ticker_queue.get(), timeout=0.1)
                        tickers_batch.append(ticker)
                except asyncio.TimeoutError:
                    pass
                
                if not tickers_batch:
                    await asyncio.sleep(0.5)
                    continue
                
                current_tickers = tickers_batch[-1] if isinstance(tickers_batch[-1], list) else tickers_batch
                
                filtered_symbols = []
                for ticker in current_tickers:
                    try:
                        symbol = ticker.get('s')
                        if not symbol or not symbol.endswith('USDT') or not symbol.isascii():
                            continue
                        
                        if any(x in symbol for x in ['BUSD', 'UP', 'DOWN', 'BULL', 'BEAR']):
                            continue
                        
                        volume = float(ticker.get('q', 0))
                        change_pct = abs(float(ticker.get('P', 0)))
                        
                        if volume > 300000 and change_pct > 0.5:
                            score = volume * change_pct
                            filtered_symbols.append({'symbol': symbol, 'score': score})
                            
                    except (ValueError, TypeError, KeyError):
                        continue
                
                if filtered_symbols:
                    filtered_symbols.sort(key=lambda x: x['score'], reverse=True)
                    new_top_symbols = [s['symbol'] for s in filtered_symbols[:self.top_n_symbols]]
                    
                    current_set = set(self.top_volatility_symbols)
                    new_set = set(new_top_symbols)
                    
                    if current_set != new_set:
                        logger.info(f"🔥 Volatil semboller güncellendi: {len(new_top_symbols)} sembol")
                        
                        newly_added = list(new_set - current_set)
                        
                        if newly_added:
                            logger.info(f"📥 {len(newly_added)} yeni sembol için veri yükleniyor...")
                            tasks = []
                            for symbol in newly_added[:10]:
                                task = asyncio.create_task(self._prefill_historical_data(symbol))
                                tasks.append(task)
                            
                            asyncio.create_task(self._wait_for_tasks(tasks))
                        
                        await self.data_handler.update_subscriptions(new_top_symbols[:50])
                        self.top_volatility_symbols = new_top_symbols
                        self._send_to_gui("volatile", new_top_symbols)
                
                last_update = current_time
                processed_count += 1
                await asyncio.sleep(0.1)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Ticker işleme hatası: {e}")
                await asyncio.sleep(5)

    async def _wait_for_tasks(self, tasks: List[asyncio.Task]):
        """Görevleri bekler"""
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.error(f"Görev hatası: {result}")
        except Exception as e:
            logger.error(f"Görev bekleme hatası: {e}")

    async def _market_analysis_loop(self):
        """Piyasa analiz döngüsü - RAM optimize"""
        analysis_count = 0
        while self._running:
            try:
                # Her 10 analizde bir bellek temizleme
                if analysis_count % 10 == 0:
                    await self._perform_memory_cleanup()
                
                await self._analyze_market_regime()
                await asyncio.sleep(self.sentiment_update_interval)
                analysis_count += 1
            except Exception as e:
                logger.error(f"Piyasa analiz hatası: {e}")
                await asyncio.sleep(60)

    async def run_live_processing(self):
        """Ana işlemeyi başlat"""
        if not self.is_ai_ready:
            logger.critical("AI modelleri hazır değil")
            return

        tasks = [
            asyncio.create_task(self._handle_raw_tickers_optimized()),
            asyncio.create_task(self._handle_klines_advanced()),
            asyncio.create_task(self._market_analysis_loop()),
        ]
        
        self._tasks = tasks
        
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Motor durduruluyor...")
        except Exception as e:
            logger.error(f"İşleme hatası: {e}")

    async def stop(self):
        """Motoru durdur"""
        self._running = False
        for task in self._tasks:
            if not task.done():
                task.cancel()
        
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()
            logger.info("HTTP Session kapatıldı.")

    def get_performance_stats(self) -> Dict[str, Any]:
        """Performans istatistiklerini getir"""
        try:
            high_conf_signals = [s for s in self.signal_history if s.priority == SignalPriority.HIGH]
            medium_conf_signals = [s for s in self.signal_history if s.priority == SignalPriority.MEDIUM]
            low_conf_signals = [s for s in self.signal_history if s.priority == SignalPriority.LOW]
            
            memory_usage = self._get_memory_usage()
            
            return {
                "total_signals": len(self.signal_history),
                "high_priority_signals": len(high_conf_signals),
                "medium_priority_signals": len(medium_conf_signals),
                "low_priority_signals": len(low_conf_signals),
                "market_regime": self.market_regime.value,
                "global_sentiment": self.global_sentiment,
                "active_symbols": len(self.top_volatility_symbols),
                "cache_size": len(self.kline_data_cache._cache),
                "memory_usage_percent": memory_usage,
                "avg_confidence_high": np.mean([s.confidence for s in high_conf_signals]) if high_conf_signals else 0,
                "avg_confidence_medium": np.mean([s.confidence for s in medium_conf_signals]) if medium_conf_signals else 0,
                "avg_confidence_low": np.mean([s.confidence for s in low_conf_signals]) if low_conf_signals else 0,
                "avg_quality_score": np.mean([s.quality_score for s in self.signal_history]) if self.signal_history else 0,
            }
        except Exception as e:
            logger.error(f"İstatistik hatası: {e}")
            return {}