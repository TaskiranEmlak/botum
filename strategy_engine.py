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
from aiohttp.client_exceptions import ClientResponseError
import queue
import gc
import psutil
import warnings  # EKSİK OLAN IMPORT EKLENDİ
from typing import List, Dict, Any, Optional, Tuple, Set
import datetime
from dataclasses import dataclass
from enum import Enum

from data_handler import DataHandler
from market_regime import MarketRegimeDetector
from smc_analyzer import SMCAnalyzer

try:
    import talib
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import auto_optimizer  # Evrimsel öğrenme için
    from auto_optimizer import SmartOptimizer, get_optimizer  # SMART OPTIMIZER v2.0
    from god_mode_brain import GodModeBrain, OrderBookAnalyzer, get_brain  # GOD MODE AI
    from ultra_fast_brain import UltraFastBrain, get_ultra_brain  # ULTRA FAST DECISION AI
    from omega_scalper import OmegaScalper, get_omega_scalper, SignalType  # OMEGA SCALPER
    from nexus_ai import NexusAI, get_nexus_ai  # NEXUS AI - Groq/Gemini entegrasyonu
    from freqai_adapter import get_freqai_adapter, FreqAIAdapter # FREQAI ADAPTER
    from market_intelligence import get_market_intelligence, MarketIntelligenceProvider  # MARKET INTEL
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
    """Optimize edilmiş veri cache sınıfı - DAHA FAZLA FIRSAT İÇİN ARTTIRILDI"""
    def __init__(self, max_size: int = 100):  # 40 → 100 (Daha fazla fırsat için)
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
        """Cache'i temizle - 8GB RAM İÇİN DAHA AGRESİF"""
        current_size = len(self._cache)
        # 8GB için daha erken temizlik (%70'te başla)
        if current_size > self.max_size * 0.7:  # 0.8 → 0.7
            # Daha fazla item sil (%30)
            items_to_remove = sorted(self._access_count.items(), key=lambda x: x[1])[:int(current_size * 0.3)]  # 0.2 → 0.3
            for symbol, _ in items_to_remove:
                if symbol in self._cache:
                    del self._cache[symbol]
                if symbol in self._access_count:
                    del self._access_count[symbol]
            gc.collect()

import json

class StrategyEngine:

    BINANCE_REST_URL = "fapi.binance.com"
    
    def __init__(self, data_handler: DataHandler, raw_ticker_queue, kline_queue, depth_queue, 
                 gui_queues: Dict[str, queue.Queue], new_signal_db_queue: asyncio.Queue):
        
        self.data_handler = data_handler
        self.raw_ticker_queue = raw_ticker_queue
        self.kline_queue = kline_queue
        self.depth_queue = depth_queue
        self.new_signal_db_queue = new_signal_db_queue
        self.gui_queues = gui_queues
        
        self.config = self.load_config()
        self.adaptive_confidence: Dict[str, float] = {}  # apply_config_filters'dan önce tanımlanmalı
        self.apply_config_filters()  # adaptive_confidence burada değerlerle doldurulacak
        
        # OPTİMİZE SEMBOL TAKİBİ - DAHA FAZLA FIRSAT İÇİN ARTTIRILDI (STABİL)
        self.top_volatility_symbols: List[str] = []
        self.volatility_update_interval = 300  # 60sn -> 300sn (5dk) - Stabil Tarama
        self.top_n_symbols = 250  # 300 -> 250 (Stabil Limit)
        
        # AI Modelleri
        self.model_xgb: Optional[xgb.XGBClassifier] = None
        self.model_lgbm: Optional[lgb.LGBMClassifier] = None
        self.model_rf: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_ai_ready = False
        
        # BOTSON 2.0 Modules
        self.regime_detector = MarketRegimeDetector()
        self.smc_analyzer = SMCAnalyzer()
        
        # Model dosyaları
        self.model_xgb_file = 'ml_model_v24_xgb.pkl'
        self.model_lgbm_file = 'ml_model_v24_lgbm.pkl'
        self.model_rf_file = 'ml_model_v24_rf.pkl'
        self.scaler_filename = 'ml_scaler_v24_ensemble.pkl'
        
        # ÖZELLİK LİSTESİ (train.py ile %100 UYUMLU)
        self.feature_names = [
            'rsi_14', 'macd_hist', 'stoch_k', 'stoch_d', 'willr_14', 'mfi_14',
            'stoch_rsi_k', 'adx_14', 'cci_14', 'roc_10',
            'ema_12_dist', 'ema_50_dist', 'ema_200_dist', 'atr_pct', 'bb_width', 'trend_strength',
            'volume_ratio', 'volume_surge', 'obv',
            'market_regime', 'signal_quality', 'htf_rsi', 'htf_ema_dist', 
            'htf_adx', 'htf_trend', 'hour_of_day', 'day_of_week', 
            'dist_to_res', 'dist_to_sup', 'btc_corr_20',
            # YENİ: En önemli feature'lar (significant_features_stats.csv'den)
            'price_change_5m', 'price_change_15m'  # En yüksek t-stat değerleri
        ]
        
        # OPTİMİZE VERİ CACHE - 8GB RAM İÇİN OPTİMİZE
        self.kline_data_cache = OptimizedDataCache(max_size=40)  # 60 → 40 (daha az RAM)
        self.depth_cache: Dict[str, Dict] = {}
        self.feature_cache: Dict[str, pd.Series] = {}
        
        # === MULTI-TIMEFRAME ANALYSIS - RAM OPTİMİZE ===
        # Farklı timeframe'ler için cache (15m, 1h, 4h) - Sınırlı boyut
        self.kline_cache_15m: Dict[str, pd.DataFrame] = {}  # 15 dakika
        self.kline_cache_1h: Dict[str, pd.DataFrame] = {}  # 1 saat
        self.kline_cache_4h: Dict[str, pd.DataFrame] = {}  # 4 saat
        self.major_symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]  # Major coinler
        self.max_mtf_cache_size = 50  # 20 -> 50 (Daha fazla sembol için)
        
        # Multi-timeframe sinyal aggregasyonu
        self.mtf_signals: Dict[str, Dict[str, Any]] = {}  # symbol -> {timeframe -> signal}
        
        # Piyasa Durumu
        self.market_regime = MarketRegime.SIDEWAYS
        self.btc_1h_data: Optional[pd.DataFrame] = None
        self.btc_5m_data: Optional[pd.DataFrame] = None  # BTC 5m verisi için
        self.eth_5m_data: Optional[pd.DataFrame] = None  # ETH 5m verisi için
        self.bnb_5m_data: Optional[pd.DataFrame] = None  # BNB 5m verisi için
        self.global_sentiment = "NEUTRAL"
        self.sentiment_update_interval = 1800
        
        # === MOMENTUM CLUSTERING ===
        # Birden fazla coin aynı anda hareket ediyorsa daha güçlü sinyal
        self.momentum_cluster_window = 300  # 5 dakika (300 saniye)
        self.momentum_cluster_threshold = 0.7  # %70 coin aynı yönde hareket ederse
        self.recent_momentum: List[Dict[str, Any]] = []  # Son momentum hareketleri
        
        # === WHALE ACTIVITY DETECTION (Market Maker Takibi) ===
        # Büyük hacim anomalilerini tespit et
        self.whale_detection_enabled = True
        self.whale_volume_multiplier = 3.0  # Normal hacmin 3 katı = whale activity
        self.whale_price_impact_threshold = 0.3  # %0.3 fiyat hareketi = anlamlı
        self.recent_whale_activities: List[Dict[str, Any]] = []  # Son whale hareketleri
        self.max_whale_history = 50  # Son 50 whale hareketi
        
        # === SCALPING MODE (Hızlı Trader) ===
        self.scalping_mode_enabled = True
        self.scalp_min_volatility = 0.5  # Minimum %0.5 ATR
        self.scalp_max_hold_time = 15  # Maximum 15 dakika tutma süresi önerisi
        self.scalp_quick_tp_multiplier = 0.8  # Normal TP'nin %80'i
        self.scalp_tight_sl_multiplier = 0.6  # Normal SL'nin %60'ı (daha dar)
        
        # === SPEED TRADING PARAMETERS ===
        self.fast_signal_cooldown = 60  # Aynı coin için 60 saniye bekleme (scalping için kısa)
    
        # === GOD MODE BRAIN - GERÇEK AI ÖĞRENME ===
        self.smart_optimizer = get_optimizer()  # SmartOptimizer v2.0 (Q-Learning)
        self.god_brain = get_brain()  # Yeni GOD MODE AI
        self.order_book_analyzer = OrderBookAnalyzer()  # Whale detection
        
        # === ULTRA FAST BRAIN - EN GELİŞMİŞ HIZLI KARAR AI ===
        self.ultra_brain = get_ultra_brain()  # Thompson Sampling + Ensemble
        logger.info("🧠 ULTRA FAST BRAIN Başlatıldı - Hızlı Karar AI Aktif")
        
        # === OMEGA SCALPER - YENİLİKÇİ SCALPING STRATEJİSİ ===
        self.omega_scalper = get_omega_scalper()  # Order Flow + Volatility Breakout
        logger.info("🚀 OMEGA SCALPER Başlatıldı - Order Flow + Volatility Breakout Aktif")
        
        # === NEXUS AI - GROQ/GEMINI API ENTEGRASYONU ===
        ai_config = self.config.get('ai_settings', {})
        if ai_config.get('enabled') and ai_config.get('groq_api_key'):
            self.nexus_ai = get_nexus_ai(ai_config)
            logger.info("🧠 NEXUS AI Başlatıldı - Groq API Entegrasyonu Aktif")
        else:
            self.nexus_ai = None
            logger.info("ℹ️ NEXUS AI devre dışı (API key yok veya disabled)")

        # === FREQAI ADAPTER - ROLLING TRAINING ===
        freqai_config = self.config.get('freqai', {})
        if freqai_config.get('enabled', False):
            self.freqai_adapter = get_freqai_adapter(self.config)
            self.freqai_adapter.start()
            logger.info("🧠 FREQAI ADAPTER Başlatıldı - Rolling Training Aktif")
        else:
            self.freqai_adapter = None
            logger.info("ℹ️ FREQAI ADAPTER devre dışı")
        
        # === MARKET INTELLIGENCE - FUNDING RATE, OI, L/S RATIO, FEAR & GREED ===
        # Profesyonel seviye piyasa istihbaratı modülü
        # Bu modül:
        # 1. Funding Rate: Perpetual futures'da funding oranını analiz eder
        #    - Yüksek pozitif funding = Aşırı long pozisyon = SHORT fırsatı
        #    - Negatif funding = Aşırı short pozisyon = LONG fırsatı
        # 2. Open Interest: Açık pozisyon miktarını takip eder
        #    - OI artıyor + Fiyat düşüyor = Short squeeze yaklaşıyor
        #    - OI azalıyor = Pozisyonlar kapatılıyor, trend zayıflıyor
        # 3. Long/Short Ratio: Trader'ların pozisyon dağılımı
        #    - L/S > 2.0 = Çoğunluk LONG, contrarian SHORT sinyali
        #    - L/S < 0.5 = Çoğunluk SHORT, contrarian LONG sinyali
        # 4. Fear & Greed Index: Piyasa duyarlılık endeksi (0-100)
        #    - 0-20: Extreme Fear = ALIŞ FIRSATI (herkes korkuyor)
        #    - 80-100: Extreme Greed = SATIŞ FIRSATI (herkes açgözlü)
        self.market_intel = get_market_intelligence()
        logger.info("📊 MARKET INTELLIGENCE Başlatıldı - Funding Rate + OI + L/S + Fear&Greed Aktif")
        
        # === OTOMATİK GEÇMİŞ VERİLERDEN ÖĞRENME ===
        try:
            god_learned = self.god_brain.learn_from_database()
            ultra_learned = self.ultra_brain.learn_from_database()
            logger.info(f"🎓 OTOMATİK ÖĞRENME: God Mode {god_learned} + Ultra Brain {ultra_learned} işlemden öğrendi")
        except Exception as e:
            logger.warning(f"Otomatik öğrenme başlatılamadı: {e}")
    

        self.aggressive_entry_enabled = True  # Agresif giriş modu
        self.confirmation_candles = 1  # Sadece 1 mum onayı (hızlı giriş)
        

        # === DYNAMIC POSITION SIZING ===
        # Win rate ve confidence'e göre pozisyon büyüklüğü
        self.position_sizing_enabled = True
        self.base_position_size = 1.0  # Base position size
        self.max_position_size = 2.0  # Maximum position size multiplier
        self.min_position_size = 0.5  # Minimum position size multiplier
        
        # OPTİMİZE PERFORMANS TRACKING - 8GB RAM İÇİN
        self.signal_history: List[TradingSignal] = []
        self.max_signal_history = 300  # 500 → 300 (daha az RAM)
        self.recent_performance: Dict[str, float] = {}
        
        # === ADAPTİF ÖĞRENME SİSTEMİ ===
        # Zaman dilimi bazlı performans takibi (0-23 saat)
        self.hourly_performance: Dict[int, Dict[str, Any]] = {
            hour: {
                'total_signals': 0,
                'wins': 0,
                'losses': 0,
                'total_pnl': 0.0,
                'win_rate': 0.0,
                'avg_pnl': 0.0,
                'last_update': datetime.datetime.now()
            } for hour in range(24)
        }
        
        # Gün bazlı performans takibi (0=Pazartesi, 6=Pazar)
        self.daily_performance: Dict[int, Dict[str, Any]] = {
            day: {
                'total_signals': 0,
                'wins': 0,
                'losses': 0,
                'total_pnl': 0.0,
                'win_rate': 0.0,
                'avg_pnl': 0.0
            } for day in range(7)
        }
        
        # Adaptif filtre çarpanları (zaman dilimine göre dinamik)
        self.adaptive_filters: Dict[str, float] = {
            'confidence_multiplier': 1.0,  # Confidence threshold çarpanı
            'stoch_rsi_k_multiplier': 1.0,  # Stoch RSI K filtre çarpanı
            'price_change_multiplier': 1.0,  # Price change filtre çarpanı
            'volatility_multiplier': 1.0,  # Volatilite filtre çarpanı
            'quality_score_multiplier': 1.0  # Quality score çarpanı
        }
        
        # Adaptif confidence threshold'lar (zaman dilimine göre)
        self.adaptive_confidence: Dict[str, float] = {
            'HIGH': self.MIN_CONFIDENCE_HIGH,
            'MEDIUM': self.MIN_CONFIDENCE_MEDIUM,
            'LOW': self.MIN_CONFIDENCE_LOW
        }
        
        # Performans analiz aralığı
        self.performance_analysis_interval = 300  # 5 dakikada bir analiz
        self.last_performance_analysis = 0
        self.min_signals_for_adaptation = 20  # 5 -> 20 (Stabil veri gereksinimi)
        self.learning_session_start = datetime.datetime.now()  # Yeni oturum başlangıcı
        
        # Session Management
        self.http_session: Optional[aiohttp.ClientSession] = None
        self._running = True
        self._tasks: List[asyncio.Task] = []
        self._loop = None
        self.signal_lock: Set[Tuple[str, datetime.datetime]] = set()

        # GELİŞMİŞ BELLEK OPTİMİZASYONU - 8GB RAM İÇİN
        self.processed_mums = set()
        self.max_processed_mums = 1000  # 500 → 1000 (daha fazla sembol için)
        self.last_memory_cleanup = 0
        self.memory_cleanup_interval = 180  # 300 → 180 (daha sık temizlik)
        self.last_cache_cleanup = 0
        self.cache_cleanup_interval = 180  # 300 → 180 (daha sık temizlik)
        
        # RAM Monitoring - 8GB RAM İÇİN OPTİMİZE
        self.process = psutil.Process()
        self.ram_warning_threshold = 60  # 70 → 60 (8GB için daha erken uyarı)
        self.ram_critical_threshold = 75  # 85 → 75 (8GB için daha agresif)
        self.ram_target_usage = 50  # Hedef RAM kullanımı (%)

    def load_config(self):
        """Config dosyasını yükle"""
        try:
            with open("config.json", 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Config yüklenemedi, varsayılanlar kullanılacak: {e}")
            return {}

    def apply_config_filters(self):
        """Config'den filtreleri yükle ve uygula"""
        filters = self.config.get('filters') or {}
        features = self.config.get('enabled_features', {})

        # Özellik anahtarlarını yükle
        self.SMART_LEARNING_ENABLED = features.get("SMART_LEARNING_ENABLED", True)
        self.FILTER_STOCH_ENABLED = features.get("FILTER_STOCH_ENABLED", True)
        self.FILTER_PRICE_DIST_ENABLED = features.get("FILTER_PRICE_DIST_ENABLED", True)
        self.FILTER_VOLATILITY_RSI_ENABLED = features.get("FILTER_VOLATILITY_RSI_ENABLED", True)
        self.FILTER_CORR_TREND_ENABLED = features.get("FILTER_CORR_TREND_ENABLED", True)
        self.FILTER_RISK_MGT_ENABLED = features.get("FILTER_RISK_MGT_ENABLED", True)
        self.ENABLE_RF_MODEL = features.get("ENABLE_RF_MODEL", False)  # Default False for RAM optimization
        
        # setattr ile dinamik olarak self üzerine ata
        self.MIN_CONFIDENCE_HIGH = filters.get("MIN_CONFIDENCE_HIGH", 0.70)
        self.MIN_CONFIDENCE_MEDIUM = filters.get("MIN_CONFIDENCE_MEDIUM", 0.65)
        self.MIN_CONFIDENCE_LOW = filters.get("MIN_CONFIDENCE_LOW", 0.60)
        
        self.MAX_STOCH_K = filters.get("MAX_STOCH_K", 50.0)
        self.MAX_STOCH_D = filters.get("MAX_STOCH_D", 50.0)
        self.MIN_STOCH_RSI_K = filters.get("MIN_STOCH_RSI_K", 20.0)
        self.MAX_STOCH_RSI_K = filters.get("MAX_STOCH_RSI_K", 100.0)
        
        self.MIN_PRICE_CHANGE_5M = filters.get("MIN_PRICE_CHANGE_5M", -0.35)
        self.MAX_PRICE_CHANGE_5M = filters.get("MAX_PRICE_CHANGE_5M", 2.0)
        
        self.MIN_DIST_TO_RES = filters.get("MIN_DIST_TO_RES", 1.8)
        self.MAX_DIST_TO_RES = filters.get("MAX_DIST_TO_RES", 8.5)
        self.MIN_DIST_TO_SUP = filters.get("MIN_DIST_TO_SUP", 0.8)
        
        self.MAX_ATR_PERCENT = filters.get("MAX_ATR_PERCENT", 1.0)
        self.MAX_BB_WIDTH = filters.get("MAX_BB_WIDTH", 3.8)
        
        self.RSI_OVERBOUGHT = filters.get("RSI_OVERBOUGHT", 78)
        self.RSI_OVERSOLD = filters.get("RSI_OVERSOLD", 48)
        
        self.MIN_BTC_CORR = filters.get("MIN_BTC_CORR", 0.30)
        self.MAX_BTC_CORR = filters.get("MAX_BTC_CORR", 1.0)
        
        self.MIN_TREND_STRENGTH = filters.get("MIN_TREND_STRENGTH", 0.15)
        self.MAX_TREND_STRENGTH = filters.get("MAX_TREND_STRENGTH", 0.7)
        
        self.MAX_EMA12_DIST = filters.get("MAX_EMA12_DIST", -0.1)
        self.MAX_CCI_14 = filters.get("MAX_CCI_14", 0.0)
        self.MAX_WILLR_14 = filters.get("MAX_WILLR_14", -10.0)
        self.MAX_EMA50_DIST = filters.get("MAX_EMA50_DIST", 1.0)
        
        self.TRAILING_STOP_ENABLED = filters.get("TRAILING_STOP_ENABLED", True)
        self.TRAILING_STOP_ACTIVATION = filters.get("TRAILING_STOP_ACTIVATION", 0.5)
        self.TRAILING_STOP_DISTANCE = filters.get("TRAILING_STOP_DISTANCE", 0.3)
        self.PARTIAL_TP_ENABLED = filters.get("PARTIAL_TP_ENABLED", True)

        # YENİ STRATEJİ AYARLARI
        self.TP_PCT_HIGH = filters.get("TP_PCT_HIGH", 1.8)
        self.SL_PCT_HIGH = filters.get("SL_PCT_HIGH", 1.0)
        self.TP_PCT_MEDIUM = filters.get("TP_PCT_MEDIUM", 1.5)
        self.SL_PCT_MEDIUM = filters.get("SL_PCT_MEDIUM", 1.0)
        self.TP_PCT_LOW = filters.get("TP_PCT_LOW", 1.0)
        self.SL_PCT_LOW = filters.get("SL_PCT_LOW", 0.6)
        
        self.PARTIAL_TP_1_TARGET = filters.get("PARTIAL_TP_1_TARGET", 1.0)
        self.PARTIAL_TP_1_AMOUNT = filters.get("PARTIAL_TP_1_AMOUNT", 50)
        self.PARTIAL_TP_2_TARGET = filters.get("PARTIAL_TP_2_TARGET", 1.5)
        self.PARTIAL_TP_2_AMOUNT = filters.get("PARTIAL_TP_2_AMOUNT", 30)
        self.PARTIAL_TP_3_TARGET = filters.get("PARTIAL_TP_3_TARGET", 2.25)
        self.PARTIAL_TP_3_AMOUNT = filters.get("PARTIAL_TP_3_AMOUNT", 20)
        
        # DİNAMİK TP/SL AYARLARI
        self.DYNAMIC_TPSL_ENABLED = filters.get("DYNAMIC_TPSL_ENABLED", False)
        self.DYNAMIC_TPSL_FACTOR = filters.get("DYNAMIC_TPSL_FACTOR", 0.2)

        # CRITICAL: YÜKSEK ETKİLİ FİLTRELER (Bug Fix)
        self.DISABLE_SELL_IN_NEUTRAL = filters.get("DISABLE_SELL_IN_NEUTRAL", False)
        self.AUTOPILOT = self.config.get("AUTOPILOT", True) # Varsayılan True

        # Autopilot açıksa, Brain'den öğrenilen kısıtlamaları zorla
        # ANCAK: Kullanıcı auto_adapt kapattıysa, BURADA override yapma!
        god_mode_opts = self.config.get('strategy', {}).get('god_mode', {})
        auto_adapt_active = god_mode_opts.get('auto_adapt_enabled', True)
        
        if self.AUTOPILOT and hasattr(self, 'god_brain') and auto_adapt_active:
            try:
                # Brain hafızasındaki son "learned" değeri config'den daha öncelikli kıl
                learned_sell_conf = self.god_brain.config.get('filters', {}).get('MIN_CONFIDENCE_HIGH', 0.65)
                if learned_sell_conf > self.MIN_CONFIDENCE_HIGH:
                    logger.info(f"🤖 AUTOPILOT: SELL Güvenini Brain'e göre yükseltiyor: {self.MIN_CONFIDENCE_HIGH} -> {learned_sell_conf}")
                    self.MIN_CONFIDENCE_HIGH = learned_sell_conf
                
                # Disable sell ayarı Brain'de varsa onu al
                # learned_disable = self.god_brain.config.get('filters', {}).get('DISABLE_SELL_IN_NEUTRAL', None)
                # if learned_disable is not None:
                #      self.DISABLE_SELL_IN_NEUTRAL = learned_disable
            except Exception as e:
                logger.error(f"Autopilot brain sync hatası: {e}")

        # Adaptif confidence'i de güncelle
        self.adaptive_confidence['HIGH'] = self.MIN_CONFIDENCE_HIGH
        self.adaptive_confidence['MEDIUM'] = self.MIN_CONFIDENCE_MEDIUM
        self.adaptive_confidence['LOW'] = self.MIN_CONFIDENCE_LOW
        
        logger.info("✅ Filtre ayarları config.json dosyasından başarıyla yüklendi.")
        logger.info("📊 AKTİF FİLTRELER:")
        logger.info(f"   - AUTOPILOT (TAM BEYİN KONTROLÜ): {self.AUTOPILOT}")
        logger.info(f"   - DISABLE_SELL_IN_NEUTRAL: {self.DISABLE_SELL_IN_NEUTRAL}")
        logger.info(f"   - SMART_LEARNING: {self.SMART_LEARNING_ENABLED}")
        logger.info(f"   - FILTER_STOCH: {self.FILTER_STOCH_ENABLED}")
        logger.info(f"   - FILTER_PRICE_DIST: {self.FILTER_PRICE_DIST_ENABLED}")
        logger.info(f"   - FILTER_VOLATILITY_RSI: {self.FILTER_VOLATILITY_RSI_ENABLED}")
        logger.info(f"   - FILTER_CORR_TREND: {self.FILTER_CORR_TREND_ENABLED}")
        logger.info(f"   - FILTER_RISK_MGT: {self.FILTER_RISK_MGT_ENABLED}")
        logger.info("📏 FİLTRE EŞİK DEĞERLERİ:")
        logger.info(f"   - MIN_CONFIDENCE: H={self.MIN_CONFIDENCE_HIGH:.2f}, M={self.MIN_CONFIDENCE_MEDIUM:.2f}, L={self.MIN_CONFIDENCE_LOW:.2f}")
        logger.info(f"   - MAX_STOCH_K: {self.MAX_STOCH_K}, MAX_STOCH_D: {self.MAX_STOCH_D}")
        logger.info(f"   - STOCH_RSI_K: {self.MIN_STOCH_RSI_K}-{self.MAX_STOCH_RSI_K}")
        logger.info(f"   - PRICE_CHANGE_5M: {self.MIN_PRICE_CHANGE_5M}% - {self.MAX_PRICE_CHANGE_5M}%")
        logger.info(f"   - MAX_ATR_PERCENT: {self.MAX_ATR_PERCENT}%, MAX_BB_WIDTH: {self.MAX_BB_WIDTH}")
        logger.info(f"   - RSI_OVERBOUGHT: {self.RSI_OVERBOUGHT}, RSI_OVERSOLD: {self.RSI_OVERSOLD}")

    # ============================================================================
    # SELF-LEARNING ENGINE (Kendi Kendine Öğrenen Sistem)
    # ============================================================================
    
    def _hot_reload_config(self) -> bool:
        """
        Config dosyasını canlı olarak yeniden yükle (restart gereksiz)
        Returns: True eğer config değiştiyse
        """
        try:
            with open("config.json", 'r', encoding='utf-8') as f:
                new_config = json.load(f)
            
            # Değişiklik var mı kontrol et
            if new_config != self.config:
                old_config = self.config.copy()
                self.config = new_config
                self.apply_config_filters()
                
                # Değişiklikleri logla
                logger.info("🔄 HOT RELOAD: Config değişiklikleri algılandı ve uygulandı!")
                
                # Nexus AI Config Update
                try:
                    from nexus_ai import get_nexus_ai
                    nexus_config = self.config.get('nexus_config', {})
                    get_nexus_ai().update_config(nexus_config)
                except Exception as e:
                    logger.error(f"Nexus AI Config reload error: {e}")
                
                # Whale detection ayarlarını da güncelle
                whale_config = new_config.get('whale_detection', {})
                if whale_config:
                    self.whale_detection_enabled = whale_config.get('enabled', True)
                    self.whale_volume_multiplier = whale_config.get('volume_multiplier', 3.0)
                    self.whale_price_impact_threshold = whale_config.get('price_impact_threshold', 0.3)
                
                return True
            return False
        except Exception as e:
            logger.error(f"Hot reload hatası: {e}")
            return False
    
    def _record_trade_result(self, symbol: str, result: str, pnl_pct: float, 
                             confidence: float, quality_score: float, features: Dict = None, type: str = "REAL"):
        """
        Trade sonucunu kaydet ve öğrenme için kullan (NEURO-EVOLUTION UPGRADE)
        
        Args:
            symbol: İşlem sembolü
            result: 'WIN' veya 'LOSS'
            pnl_pct: Kar/zarar yüzdesi
            confidence: AI confidence değeri
            quality_score: Sinyal kalite skoru
            features: Sinyal özellikleri (opsiyonel)
            type: 'REAL' veya 'SHADOW'
        """
        try:
            is_win = (result == "WIN")
            
            # Trade Data Dictionary Oluştur
            trade_data = {
                'symbol': symbol,
                'direction': features.get('signal_type', 'BUY') if features else 'BUY',
                'pnl': pnl_pct,
                'is_win': is_win,
                'confidence': confidence,
                'quality_score': quality_score,
                'market_regime': self.market_regime.value if hasattr(self.market_regime, 'value') else str(self.market_regime),
                'features': features,
                'timestamp': datetime.datetime.now().isoformat()
            }

            # 1. GOD MODE BRAIN Learning (Gerçek AI Öğrenme - İstatistiksel)
            self.god_brain.learn_from_trade(trade_data)
            
            # 2. GROQ ANALYSIS (LLM Tabanlı Derin Analiz - Asenkron)
            # KULLANICI İSTEĞİ: Her işlemde sormasın, toplu öğrenme (Batch Learning) yapsın.
            # try:
            #     loop = asyncio.get_running_loop()
            #     loop.create_task(self.god_brain.analyze_trade_pattern_with_ai(trade_data))
            #     logger.debug(f"🧠 Groq Trade Analizi Tetiklendi: {symbol}")
            # except Exception as e:
            #     logger.debug(f"Groq Analizi asenkron başlatılamadı: {e}")
            
            # 3. ULTRA FAST BRAIN Learning (Online Learning - Anında Güncelleme)
            self.ultra_brain.learn({
                'symbol': symbol,
                'direction': trade_data['direction'],
                'pnl': pnl_pct,
                'is_win': is_win,
                'confidence': confidence,
                'features': features if isinstance(features, dict) else {},
                'market_regime': trade_data['market_regime']
            })
            
            if type == "SHADOW":
                # Shadow trade ise istatistikleri kirletme, sadece öğren
                return

            now = datetime.datetime.now()
            hour = now.hour
            day = now.weekday()
            
            # Saatlik performansı güncelle
            self.hourly_performance[hour]['total_signals'] += 1
            self.hourly_performance[hour]['total_pnl'] += pnl_pct
            self.hourly_performance[hour]['last_update'] = now
            
            if result == 'WIN':
                self.hourly_performance[hour]['wins'] += 1
            else:
                self.hourly_performance[hour]['losses'] += 1
            
            # Win rate hesapla
            total = self.hourly_performance[hour]['total_signals']
            wins = self.hourly_performance[hour]['wins']
            self.hourly_performance[hour]['win_rate'] = (wins / total * 100) if total > 0 else 0
            self.hourly_performance[hour]['avg_pnl'] = self.hourly_performance[hour]['total_pnl'] / total if total > 0 else 0
            
            # Günlük performansı güncelle
            self.daily_performance[day]['total_signals'] += 1
            self.daily_performance[day]['total_pnl'] += pnl_pct
            
            if result == 'WIN':
                self.daily_performance[day]['wins'] += 1
            else:
                self.daily_performance[day]['losses'] += 1
            
            total_day = self.daily_performance[day]['total_signals']
            wins_day = self.daily_performance[day]['wins']
            self.daily_performance[day]['win_rate'] = (wins_day / total_day * 100) if total_day > 0 else 0
            
            # Sonucu son işlemlere ekle (öğrenme için)
            self.recent_performance[symbol] = {
                'result': result,
                'pnl': pnl_pct,
                'confidence': confidence,
                'quality_score': quality_score,
                'timestamp': now,
                'features': features
            }
            
            logger.info(f"📊 ÖĞRENME: {symbol} | {result} | PnL: {pnl_pct:+.2f}% | Saat: {hour} Win Rate: {self.hourly_performance[hour]['win_rate']:.1f}%")
            
            # Adaptasyon tetikle (her 10 trade'de bir)
            if total % 10 == 0:
                self._adapt_filters_from_performance()
                
        except Exception as e:
            logger.error(f"Trade sonucu kaydetme hatası: {e}")
    
    def _adapt_filters_from_performance(self):
        """
        Performans verilerine göre filtreleri otomatik adapte et
        SADECE bu oturumda kaydedilen trade'leri kullanır!
        """
        try:
            # Check if auto-adaptation is enabled
            god_mode_opts = self.config.get('strategy', {}).get('god_mode', {})
            if not god_mode_opts.get('auto_adapt_enabled', True):
                return

            now = datetime.datetime.now()
            
            # Sadece bu oturumda kaydedilen sinyalleri say
            session_signals = 0
            session_wins = 0
            session_pnl = 0.0
            
            for symbol, perf in self.recent_performance.items():
                # Sadece bu oturumda kaydedilenleri al
                if perf.get('timestamp', now) >= self.learning_session_start:
                    session_signals += 1
                    if perf.get('result') == 'WIN':
                        session_wins += 1
                    session_pnl += perf.get('pnl', 0)
            
            if session_signals < self.min_signals_for_adaptation:
                logger.debug(f"Adaptasyon için yetersiz OTURUM sinyali: {session_signals}/{self.min_signals_for_adaptation}")
                return
            
            recent_win_rate = (session_wins / session_signals * 100) if session_signals > 0 else 50
            avg_pnl = session_pnl / session_signals if session_signals > 0 else 0
            
            logger.info(f"🧠 ADAPTASYON ANALİZİ: Bu oturum | {session_signals} sinyal | Win Rate: {recent_win_rate:.1f}% | Avg PnL: {avg_pnl:+.2f}%")
            
            
            # === ADAPTASYON KURALLARI (YUMUŞATILMIŞ) ===
            # Not: Çok agresif değişiklikler botu kilitleyebilir!
            
            # 1. Win rate çok düşükse -> Hafif artır (MAX 1.10x - daha da yumuşak)
            if recent_win_rate < 40:
                # Güvenlik önlemi: Max 1.1x (sonsuz artışı engelle)
                if self.adaptive_filters['confidence_multiplier'] < 1.1:
                    new_mult = min(1.1, self.adaptive_filters['confidence_multiplier'] + 0.02)
                    self.adaptive_filters['confidence_multiplier'] = new_mult
                    
                    # Log
                    logger.warning(f"⚠️ Düşük win rate! Confidence hafif artırıldı: {new_mult:.2f}x")
                else:
                    logger.info("⚠️ Düşük win rate ama MAX Confidence çarpanına (1.1x) ulaşıldı.")
                
                # Değerleri güncelle
                self.adaptive_confidence['HIGH'] = min(0.75, self.MIN_CONFIDENCE_HIGH * self.adaptive_filters['confidence_multiplier'])
                self.adaptive_confidence['MEDIUM'] = min(0.65, self.MIN_CONFIDENCE_MEDIUM * self.adaptive_filters['confidence_multiplier'])
            
            # 2. Win rate ortalama -> Normal tut
            elif recent_win_rate >= 40 and recent_win_rate <= 60:
                # Yavaşça normale dön
                if self.adaptive_filters['confidence_multiplier'] > 1.0:
                    self.adaptive_filters['confidence_multiplier'] -= 0.01
                elif self.adaptive_filters['confidence_multiplier'] < 1.0:
                    self.adaptive_filters['confidence_multiplier'] += 0.01
                logger.info(f"📊 Ortalama win rate, confidence stabil: {self.adaptive_filters['confidence_multiplier']:.2f}x")
            
            # 3. Win rate iyi -> Hafif düşür (MIN 0.90x - çok agresif olma)
            elif recent_win_rate > 60:
                new_mult = max(0.90, self.adaptive_filters['confidence_multiplier'] - 0.02)
                self.adaptive_filters['confidence_multiplier'] = new_mult
                self.adaptive_confidence['HIGH'] = max(0.50, self.MIN_CONFIDENCE_HIGH * new_mult)
                self.adaptive_confidence['MEDIUM'] = max(0.45, self.MIN_CONFIDENCE_MEDIUM * new_mult)
                logger.info(f"🔥 İyi win rate! Confidence hafif düşürüldü: {new_mult:.2f}x")
            
            # Confidence değerlerini güncelle
            self.adaptive_confidence['HIGH'] = self.MIN_CONFIDENCE_HIGH * self.adaptive_filters['confidence_multiplier']
            self.adaptive_confidence['MEDIUM'] = self.MIN_CONFIDENCE_MEDIUM * self.adaptive_filters['confidence_multiplier']
            
            # 3. Ortalama PnL negatifse -> Volatilite filtresini sıkılaştır
            if avg_pnl < -0.3:
                self.adaptive_filters['volatility_multiplier'] = min(1.5, self.adaptive_filters['volatility_multiplier'] + 0.1)
                logger.warning(f"⚠️ Negatif PnL! Volatilite filtresi sıkılaştırıldı: {self.adaptive_filters['volatility_multiplier']:.2f}x")
            elif avg_pnl > 0.5:
                self.adaptive_filters['volatility_multiplier'] = max(0.8, self.adaptive_filters['volatility_multiplier'] - 0.05)
                
            # 4. Quality score çarpanı - son sonuçlara göre ayarla
            if recent_win_rate < 50:
                self.adaptive_filters['quality_score_multiplier'] = min(1.3, self.adaptive_filters['quality_score_multiplier'] + 0.05)
            elif recent_win_rate > 65:
                self.adaptive_filters['quality_score_multiplier'] = max(0.9, self.adaptive_filters['quality_score_multiplier'] - 0.03)
            
            # Adaptasyon sonuçlarını logla
            logger.info(f"🧠 ADAPTASYON SONUCU:")
            logger.info(f"   - Confidence Mult: {self.adaptive_filters['confidence_multiplier']:.2f}x")
            logger.info(f"   - Volatility Mult: {self.adaptive_filters['volatility_multiplier']:.2f}x")
            logger.info(f"   - Quality Score Mult: {self.adaptive_filters['quality_score_multiplier']:.2f}x")
            logger.info(f"   - Aktif Confidence: HIGH={self.adaptive_confidence['HIGH']:.2f}, MEDIUM={self.adaptive_confidence['MEDIUM']:.2f}")
            
        except Exception as e:
            logger.error(f"Filtre adaptasyonu hatası: {e}")
    
    def _get_hour_performance_multiplier(self) -> float:
        """
        Mevcut saatin performansına göre sinyal gücü çarpanı döndür
        İyi saatlerde bonus, kötü saatlerde ceza
        """
        try:
            current_hour = datetime.datetime.now().hour
            hour_perf = self.hourly_performance[current_hour]
            
            if hour_perf['total_signals'] < 5:
                return 1.0  # Yeterli veri yok
            
            win_rate = hour_perf['win_rate']
            
            # Win rate'e göre çarpan
            if win_rate >= 70:
                return 1.3  # %30 bonus
            elif win_rate >= 60:
                return 1.15  # %15 bonus
            elif win_rate >= 50:
                return 1.0  # Normal
            elif win_rate >= 40:
                return 0.85  # %15 ceza
            else:
                return 0.7  # %30 ceza
                
        except Exception as e:
            logger.debug(f"Saat çarpanı hatası: {e}")
            return 1.0
    
    def _should_skip_signal_by_learning(self, confidence: float, quality_score: float) -> Tuple[bool, str]:
        """
        Öğrenme sistemine göre sinyali atlamalı mıyız?
        Returns: (atla_mı, sebep)
        """
        try:
            # 1. HARD LIMIT CHECK (ASLA config'den düşük olamaz)
            config_min_confidence = self.MIN_CONFIDENCE_LOW  # Base threshold (from config)
            
            if confidence < config_min_confidence:
                return True, f"Güven Yetersiz: {confidence:.2f} < {config_min_confidence:.2f} (Strict Config Limit)"

            # 2. Adaptif confidence kontrolü (Sadece YÜKSELTMEK için)
            adapted_confidence_low = self.adaptive_confidence.get('LOW', 0.60)
            
            # Saatlik performans çarpanı (Sadece kötü saatlerde cezalandır, iyilerde gevşetme)
            hour_multiplier = self._get_hour_performance_multiplier()
            if hour_multiplier > 1.0: 
                hour_multiplier = 1.0 # Bonus yok, sadece ceza var
            
            # Efektif confidence threshold
            effective_threshold = adapted_confidence_low / hour_multiplier
            
            # Quality score da adaptif çarpan ile kontrol et
            adapted_quality_threshold = 60 * self.adaptive_filters['quality_score_multiplier']
            
            if confidence < effective_threshold:
                return True, f"Adaptif confidence yetersiz: {confidence:.2f} < {effective_threshold:.2f}"
            
            if quality_score < adapted_quality_threshold:
                return True, f"Adaptif quality score yetersiz: {quality_score:.1f} < {adapted_quality_threshold:.1f}"
            
            # Kötü saat kontrolü - GEÇİCİ OLARAK KAPALI (veri toplama için)
            # current_hour = datetime.datetime.now().hour
            # hour_data = self.hourly_performance.get(current_hour, {})
            # hour_trade_count = hour_data.get('total', 0) if isinstance(hour_data, dict) else 0
            # 
            # # En az 10 trade olmadan saat bazlı engelleme YAPMA
            # if hour_multiplier < 0.5 and hour_trade_count >= 10:
            #     return True, f"Kötü performanslı saat: {current_hour}:00 (mult: {hour_multiplier:.2f}, trades: {hour_trade_count})"
            
            return False, "OK"
            
        except Exception as e:
            logger.debug(f"Öğrenme kontrolü hatası: {e}")
            return True, "Hata - GÜVENLİK İÇİN REDDEDİLDİ"
    
    async def _learning_loop(self):
        """
        Arka planda çalışan EVRİMSEL ÖĞRENME döngüsü
        Her 1 dakikada: Hot reload + Auto-Optimizer + Adaptasyon
        """
        logger.info("🧠 Self-Learning Engine başlatıldı (EVRİMSEL MOD)")
        
        last_optimization_time = 0
        
        while self._running:
            try:
                await asyncio.sleep(60)  # 1 dakika bekle (Hızlı tepki için)
                
                current_time = asyncio.get_event_loop().time()
                
                # 1. Hot reload kontrolü
                config_changed = self._hot_reload_config()
                if config_changed:
                    logger.info("🔄 Config hot-reload tamamlandı")
                
                # 2. Auto-Optimizer Çalıştır (Her 5 dakikada bir)
                if current_time - last_optimization_time > 300:
                    try:
                        # Blocking olmaması için thread içinde çalıştır
                        loop = asyncio.get_running_loop()
                        logs = await loop.run_in_executor(None, auto_optimizer.analyze_and_optimize, True)
                        
                        if logs:
                            for log in logs:
                                if "GÜNCELLEME" in log or "PANIC" in log or "EVOLUTION" in log:
                                    logger.info(f"🧬 {log}")
                                    # Önemli değişiklikleri GUI'ye bildir
                                    self._send_to_gui("focus", {"status": f"🧬 {log}"})
                                    
                        last_optimization_time = current_time
                    except Exception as e:
                        logger.error(f"Auto-optimizer çalıştırma hatası: {e}")
                
                # 3. Runtime Adaptasyon (Anlık tepki)
                self._adapt_filters_from_performance()
                
                # 3. Günlük performans özeti (her gece yarısı)
                now = datetime.datetime.now()
                if now.hour == 0 and now.minute < 5:
                    self._log_daily_performance_summary()
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Learning loop hatası: {e}")
                await asyncio.sleep(60)
    
    def _log_daily_performance_summary(self):
        """Günlük performans özetini logla"""
        try:
            today = datetime.datetime.now().weekday()
            yesterday = (today - 1) % 7
            
            perf = self.daily_performance[yesterday]
            if perf['total_signals'] > 0:
                logger.info("=" * 50)
                logger.info("📊 GÜNLÜK PERFORMANS ÖZETİ")
                logger.info(f"   Toplam Sinyal: {perf['total_signals']}")
                logger.info(f"   Kazanan: {perf['wins']} | Kaybeden: {perf['losses']}")
                logger.info(f"   Win Rate: {perf['win_rate']:.1f}%")
                logger.info(f"   Toplam PnL: {perf['total_pnl']:+.2f}%")
                logger.info("=" * 50)
        except Exception as e:
            logger.error(f"Günlük özet hatası: {e}")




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
            # Eşzamanlılık kontrolü (Rate Limit Koruması)
            sem = asyncio.Semaphore(10)
            
            async def bounded_prefill(sym):
                async with sem:
                    await self._prefill_historical_data(sym)

            async def bounded_load_mtf(sym):
                async with sem:
                    await self._load_multi_timeframe_data(sym)

            # İlk veri yüklemesi (Paralel)
            tasks = []
            for symbol in initial_symbols[:100]:  # 40 → 100
                tasks.append(bounded_prefill(symbol))
                # Multi-timeframe verilerini de yükle
                tasks.append(bounded_load_mtf(symbol))
            
            # Major coinler için veri yükle
            major_coins_to_load = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
            for major_coin in major_coins_to_load:
                if major_coin not in initial_symbols:
                    tasks.append(bounded_prefill(major_coin))
                    tasks.append(bounded_load_mtf(major_coin))
            
            # Major coinler için multi-timeframe yükle
            for major_symbol in self.major_symbols:
                if major_symbol not in initial_symbols[:100]:  # 40 → 100
                    tasks.append(bounded_load_mtf(major_symbol))
            
            await asyncio.gather(*tasks, return_exceptions=True)
            
            # Major coin verilerini özel olarak sakla
            if "BTCUSDT" in self.kline_data_cache:
                self.btc_5m_data = self.kline_data_cache["BTCUSDT"]
            if "ETHUSDT" in self.kline_data_cache:
                self.eth_5m_data = self.kline_data_cache["ETHUSDT"]
            if "BNBUSDT" in self.kline_data_cache:
                self.bnb_5m_data = self.kline_data_cache["BNBUSDT"]
            
            logger.info(f"✅ Multi-timeframe verileri yüklendi: 15m={len(self.kline_cache_15m)}, 1h={len(self.kline_cache_1h)}, 4h={len(self.kline_cache_4h)}")
            logger.info(f"✅ Major coin tracking: BTC={self.btc_5m_data is not None}, ETH={self.eth_5m_data is not None}, BNB={self.bnb_5m_data is not None}")
            
            # Abonelikları güncelle - DAHA FAZLA FIRSAT (AMA LİMİT DAHİLİNDE)
            # Binance Combined Stream Limiti: 200 streams
            # 70 sembol * 2 (kline + depth) = 140 stream
            # Geriye 60 stream kalır (AggTrade takibi için yeterli)
            symbol_limit = 70
            await self.data_handler.update_subscriptions(initial_symbols[:symbol_limit])
            
            # Geçmiş performans verilerini yükle (adaptif öğrenme için)
            await self._load_historical_performance()
            
            logger.info("✅ ADAPTİF ÖĞRENME SİSTEMİ AKTİF")
            logger.info("🎯 HEDEF: %75+ BAŞARI ORANI (Zaman Dilimine Göre Dinamik)")
            logger.info("💾 BELLEK ODAKLI OPTİMİZASYON AKTİF")
            logger.info(f"🔍 {len(initial_symbols[:symbol_limit])} SEMBOL İZLENİYOR (Stream Limit Korumalı)")
            logger.info("🧠 24 SAAT ADAPTİF ÖĞRENME MODU: AÇIK")
            self._send_to_gui("focus", {"status": "ADAPTİF ÖĞRENME MOTORU HAZIR - 24/7 AKTİF"})
            
            # Self-Learning Engine'i arka planda başlat
            learning_task = asyncio.create_task(self._learning_loop())
            self._tasks.append(learning_task)
            logger.info("🧠 SELF-LEARNING ENGINE başlatıldı - Gerçek zamanlı adaptasyon aktif!")

            # FreqAI Data Provider Setup
            if hasattr(self, 'freqai_adapter') and self.freqai_adapter:
                self.freqai_adapter.set_data_provider(self.get_freqai_data_sync)
                logger.info("🔗 FreqAI Data Provider linked to StrategyEngine.")
            
            return True
        except Exception as e:
            logger.error(f"Initialize hatası: {e}", exc_info=True)
            return False
    
    async def _load_historical_performance(self):
        """Veritabanından geçmiş performans verilerini yükle (adaptif öğrenme için)"""
        try:
            # Bu fonksiyon app.py'deki DatabaseManager'a erişemez
            # Bu yüzden sadece runtime'da öğrenecek
            logger.info("📊 Adaptif öğrenme sistemi başlatıldı - Runtime performans takibi aktif")
        except Exception as e:
            logger.error(f"Geçmiş performans yükleme hatası: {e}")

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
            
            if self.ENABLE_RF_MODEL:
                if os.path.exists(self.model_rf_file):
                    with open(self.model_rf_file, 'rb') as f: 
                        self.model_rf = pickle.load(f)
                    logger.info("✅ Random Forest model loaded")
                else:
                    logger.warning("⚠️ Random Forest model file not found, skipping")
                    self.model_rf = None
            else:
                logger.info("ℹ️ Random Forest model disabled for RAM optimization")
                self.model_rf = None

            with open(self.scaler_filename, 'rb') as f: 
                self.scaler = pickle.load(f)
            
            self.is_ai_ready = True
            logger.info("✅ AI modelleri yüklendi")
            return True
        except Exception as e:
            logger.error(f"Model yükleme hatası: {e}")
            return False

    async def _get_top_volatile_symbols_rest(self) -> List[str]:
        """REST API'den volatil sembolleri al (Retry mekanizmalı)"""
        url = f"https://{self.BINANCE_REST_URL}/fapi/v1/ticker/24hr"
        
        max_retries = 3
        for attempt in range(max_retries):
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
                                # FIRSAT EŞİTLİĞİ FORMÜLÜ:
                                # Hacmin logaritmasını alarak "Devasa Hacim" etkisini kırıyoruz.
                                # Böylece %10 yükselen küçük coin, %1 yükselen BTC'yi geçebiliyor.
                                if volume > 500000 and change_pct > 0.8:
                                    # np.log10(10 Milyon) = 7, np.log10(10 Milyar) = 10
                                    # Aradaki uçurum kapanıyor, fiyat hareketi (change_pct) belirleyici oluyor.
                                    score = np.log10(volume) * (change_pct ** 1.5) # Volatiliteye biraz daha ağırlık (1.5 üs)
                                    filtered.append({'symbol': s, 'score': score})
                            except (ValueError, TypeError):
                                continue
                    
                    sorted_symbols = sorted(filtered, key=lambda x: x['score'], reverse=True)
                    # DEBUG: Filtrelenmiş sembol sayısı
                    logger.info(f"DEBUG: Volatilite taraması sonucu: {len(filtered)} sembol bulundu (Hedef: {self.top_n_symbols})")
                    
                    return [s['symbol'] for s in sorted_symbols[:self.top_n_symbols]]
            
            except ClientResponseError as e:
                if e.status == 429:
                    wait_time = (attempt + 1) * 2
                    logger.warning(f"⚠️ API Limit (429) - {wait_time}s bekleniyor... (Deneme {attempt+1}/{max_retries})")
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception(f"REST veri hatası: {e}")
                    return []
            except Exception as e:
                logger.exception(f"REST veri hatası: {e}")
                return []
        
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

    async def _fetch_full_history(self, pair: str, days: int) -> Optional[pd.DataFrame]:
        """FreqAI eğitimi için uzun dönem veri çek (Pagination)"""
        try:
            interval = '5m' # FreqAI genelde 5m kullanıyor
            total_candles = days * 24 * 12
            limit_per_call = 1000
            
            all_dfs = []
            end_time = None # Şimdi
            
            calls_needed = (total_candles // limit_per_call) + 2 # Biraz fazladan
            
            current_count = 0
            
            for _ in range(calls_needed):
                url = f"https://{self.BINANCE_REST_URL}/fapi/v1/klines"
                # Parametreler: Sembol, aralık, limit. endTime varsa ekle.
                params = {'symbol': pair, 'interval': interval, 'limit': limit_per_call}
                if end_time:
                    params['endTime'] = int(end_time)
                
                async with self.http_session.get(url, params=params, timeout=10) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    
                    if not data:
                        break
                        
                    # Veriyi işle
                    df_chunk = pd.DataFrame(data, columns=[
                        'time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                        'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
                        'taker_buy_quote_asset_volume', 'ignore'
                    ])
                    df_chunk['time'] = pd.to_datetime(df_chunk['time'], unit='ms')
                    df_chunk.set_index('time', inplace=True)
                    
                    # Sayısallaştır
                    cols = ['open', 'high', 'low', 'close', 'volume']
                    for c in cols:
                        df_chunk[c] = pd.to_numeric(df_chunk[c], errors='coerce').astype('float32')
                    df_chunk = df_chunk[cols]
                    
                    all_dfs.append(df_chunk)
                    
                    # Update end_time for next page (oldest time - 1ms)
                    first_time_ms = data[0][0]
                    end_time = first_time_ms - 1
                    
                    current_count += len(df_chunk)
                    if current_count >= total_candles:
                        break
                        
                    await asyncio.sleep(0.1) # Rate limit koruması
            
            if not all_dfs:
                return None
                
            # Combine and sort (oldest first)
            full_df = pd.concat(all_dfs)
            full_df = full_df.sort_index()
            # Remove duplicates
            full_df = full_df[~full_df.index.duplicated(keep='first')]
            
            return full_df

        except Exception as e:
            logger.error(f"Full history fetch error for {pair}: {e}")
            return None

    def get_freqai_data_sync(self, pair: str, days: int) -> Optional[pd.DataFrame]:
        """Thread-safe sync wrapper for fetching history"""
        if not self._loop:
            logger.error("Event loop not available for sync data fetch.")
            return None
            
        future = asyncio.run_coroutine_threadsafe(self._fetch_full_history(pair, days), self._loop)
        try:
            return future.result(timeout=60) # 60s timeout
        except Exception as e:
            logger.error(f"Sync data fetch error: {e}")
            return None
    
    async def _load_multi_timeframe_data(self, symbol: str):
        """Multi-timeframe verilerini yükle (15m, 1h, 4h)"""
        try:
            tasks = []
            # 15m verisi
            if symbol not in self.kline_cache_15m:
                tasks.append(self._get_historical_klines(symbol, '15m', 100))
            # 1h verisi
            if symbol not in self.kline_cache_1h:
                tasks.append(self._get_historical_klines(symbol, '1h', 100))
            # 4h verisi (sadece major coinler için)
            if symbol in self.major_symbols and symbol not in self.kline_cache_4h:
                tasks.append(self._get_historical_klines(symbol, '4h', 50))
            
            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                idx = 0
                if symbol not in self.kline_cache_15m and idx < len(results):
                    if not isinstance(results[idx], Exception) and results[idx] is not None:
                        self.kline_cache_15m[symbol] = results[idx]
                    idx += 1
                if symbol not in self.kline_cache_1h and idx < len(results):
                    if not isinstance(results[idx], Exception) and results[idx] is not None:
                        self.kline_cache_1h[symbol] = results[idx]
                    idx += 1
                if symbol in self.major_symbols and symbol not in self.kline_cache_4h and idx < len(results):
                    if not isinstance(results[idx], Exception) and results[idx] is not None:
                        self.kline_cache_4h[symbol] = results[idx]
        except Exception as e:
            logger.debug(f"Multi-timeframe yükleme hatası {symbol}: {e}")
    
    def _analyze_multi_timeframe_signals(self, symbol: str) -> Dict[str, Any]:
        """Multi-timeframe sinyalleri analiz et ve birleştir"""
        mtf_analysis = {
            '5m_signal': None,
            '15m_signal': None,
            '1h_signal': None,
            '4h_signal': None,
            'consensus': 0,  # -1: SELL, 0: NEUTRAL, 1: BUY
            'strength': 0.0  # 0-1 arası güç
        }
        
        try:
            # 5m analizi (ana timeframe)
            if symbol in self.kline_data_cache:
                df_5m = self.kline_data_cache[symbol]
                if len(df_5m) >= 50:
                    features_5m = self._calculate_advanced_features(symbol, df_5m)
                    if features_5m is not None:
                        pred_5m, conf_5m = self._predict_ai(features_5m)
                        if pred_5m and pred_5m != 0:
                            mtf_analysis['5m_signal'] = {'direction': pred_5m, 'confidence': conf_5m}
            
            # 15m analizi
            if symbol in self.kline_cache_15m:
                df_15m = self.kline_cache_15m[symbol]
                if len(df_15m) >= 50:
                    features_15m = self._calculate_advanced_features(symbol, df_15m)
                    if features_15m is not None:
                        pred_15m, conf_15m = self._predict_ai(features_15m)
                        if pred_15m and pred_15m != 0:
                            mtf_analysis['15m_signal'] = {'direction': pred_15m, 'confidence': conf_15m}
            
            # 1h analizi
            if symbol in self.kline_cache_1h:
                df_1h = self.kline_cache_1h[symbol]
                if len(df_1h) >= 50:
                    features_1h = self._calculate_advanced_features(symbol, df_1h)
                    if features_1h is not None:
                        pred_1h, conf_1h = self._predict_ai(features_1h)
                        if pred_1h and pred_1h != 0:
                            mtf_analysis['1h_signal'] = {'direction': pred_1h, 'confidence': conf_1h}
            
            # 4h analizi (sadece major coinler)
            if symbol in self.kline_cache_4h:
                df_4h = self.kline_cache_4h[symbol]
                if len(df_4h) >= 50:
                    features_4h = self._calculate_advanced_features(symbol, df_4h)
                    if features_4h is not None:
                        pred_4h, conf_4h = self._predict_ai(features_4h)
                        if pred_4h and pred_4h != 0:
                            mtf_analysis['4h_signal'] = {'direction': pred_4h, 'confidence': conf_4h}
            
            # Consensus hesapla (weighted average)
            signals = []
            weights = {'5m': 0.4, '15m': 0.3, '1h': 0.2, '4h': 0.1}
            
            for tf, weight in weights.items():
                signal_key = f'{tf}_signal'
                if mtf_analysis[signal_key]:
                    sig = mtf_analysis[signal_key]
                    # 1=BUY, 2=SELL -> 1 ve -1'e çevir
                    direction = 1 if sig['direction'] == 1 else -1
                    signals.append(direction * sig['confidence'] * weight)
            
            if signals:
                consensus_score = sum(signals)
                mtf_analysis['consensus'] = 1 if consensus_score > 0.3 else (-1 if consensus_score < -0.3 else 0)
                mtf_analysis['strength'] = abs(consensus_score)
            
            return mtf_analysis
        
        except Exception as e:
            logger.debug(f"Multi-timeframe analiz hatası {symbol}: {e}")
            return mtf_analysis
    
    def _check_momentum_cluster(self, symbol: str, signal_type: str) -> bool:
        """Momentum clustering kontrolü - Birden fazla coin aynı anda hareket ediyor mu?"""
        try:
            current_time = datetime.datetime.now()
            
            # Son 5 dakikadaki momentum hareketlerini filtrele
            recent_moves = [
                m for m in self.recent_momentum 
                if (current_time - m['timestamp']).total_seconds() < self.momentum_cluster_window
            ]
            
            if len(recent_moves) < 3:  # Yeterli veri yok
                return True  # Veto yapma
            
            # Aynı yönde hareket eden coin sayısı
            same_direction = sum(1 for m in recent_moves if m['direction'] == signal_type)
            cluster_ratio = same_direction / len(recent_moves) if recent_moves else 0
            
            # %70'den fazla coin aynı yönde hareket ediyorsa güçlü sinyal
            if cluster_ratio >= self.momentum_cluster_threshold:
                logger.info(f"🔥 MOMENTUM CLUSTER: {symbol} {signal_type} - {cluster_ratio*100:.1f}% coin aynı yönde")
                return True
            
            # %30'dan az coin aynı yönde hareket ediyorsa zayıf sinyal
            if cluster_ratio < 0.3:
                logger.debug(f"⚠️ Zayıf momentum: {symbol} {signal_type} - Sadece {cluster_ratio*100:.1f}% coin aynı yönde")
                return False
            
            return True
        
        except Exception as e:
            logger.debug(f"Momentum cluster hatası: {e}")
            return True  # Hata durumunda veto yapma
    
    def _calculate_dynamic_position_size(self, confidence: float, quality_score: float, 
                                         hour_perf: Dict[str, Any]) -> float:
        """Win rate ve confidence'e göre dinamik pozisyon büyüklüğü"""
        if not self.position_sizing_enabled:
            return self.base_position_size
        
        try:
            # Base multiplier
            multiplier = self.base_position_size
            
            # Confidence bonus (0.5-1.0 arası)
            confidence_bonus = (confidence - 0.5) * 2.0  # 0.5 -> 0, 1.0 -> 1.0
            multiplier += confidence_bonus * 0.5
            
            # Quality score bonus (0-100 arası)
            quality_bonus = (quality_score / 100) * 0.3
            multiplier += quality_bonus
            
            # Hourly performance bonus
            if hour_perf['total_signals'] >= 5:
                if hour_perf['win_rate'] > 70:
                    multiplier += 0.3  # İyi performans bonusu
                elif hour_perf['win_rate'] < 40:
                    multiplier -= 0.2  # Kötü performans cezası
            
            # Sınırla
            multiplier = max(self.min_position_size, min(self.max_position_size, multiplier))
            
            return multiplier
        
        except Exception as e:
            logger.debug(f"Position sizing hatası: {e}")
            return self.base_position_size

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

    # ============================================================================
    # WHALE ACTIVITY DETECTION (Market Maker Takibi)
    # ============================================================================
    
    def _detect_whale_activity(self, symbol: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Whale (Balina) aktivitesini tespit et - Piyasa Yapıcı Hareketleri
        
        Tespit kriterleri:
        1. Hacim spike'ı (normal hacmin 3+ katı)
        2. Fiyat etkisi (hacim spike'ı ile anlamlı fiyat hareketi)
        3. Absorption (büyük hacme rağmen fiyat hareketi yok = accumulation/distribution)
        """
        whale_data = {
            'detected': False,
            'type': None,  # 'ACCUMULATION', 'DISTRIBUTION', 'PUMP', 'DUMP'
            'volume_spike': 0.0,
            'price_impact': 0.0,
            'confidence': 0.0,
            'direction': 0  # 1=Bullish, -1=Bearish, 0=Neutral
        }
        
        try:
            if not self.whale_detection_enabled or df is None or len(df) < 20:
                return whale_data
            
            volume = df['volume'].astype(np.float64).values
            close = df['close'].astype(np.float64).values
            high = df['high'].astype(np.float64).values
            low = df['low'].astype(np.float64).values
            
            # Son mum analizi
            last_volume = volume[-1]
            avg_volume = np.mean(volume[-20:-1])  # Son 20 mumun ortalaması (son hariç)
            
            if avg_volume == 0:
                return whale_data
            
            volume_ratio = last_volume / avg_volume
            
            # Fiyat değişimi
            price_change = ((close[-1] - close[-2]) / close[-2]) * 100 if close[-2] != 0 else 0
            candle_range = ((high[-1] - low[-1]) / close[-1]) * 100 if close[-1] != 0 else 0
            
            # Whale tespiti
            if volume_ratio >= self.whale_volume_multiplier:
                whale_data['detected'] = True
                whale_data['volume_spike'] = volume_ratio
                whale_data['price_impact'] = abs(price_change)
                
                # Tip belirleme
                if abs(price_change) < self.whale_price_impact_threshold:
                    # Büyük hacim ama az fiyat hareketi = Accumulation/Distribution
                    if price_change >= 0:
                        whale_data['type'] = 'ACCUMULATION'
                        whale_data['direction'] = 1  # Bullish hazırlık
                    else:
                        whale_data['type'] = 'DISTRIBUTION'
                        whale_data['direction'] = -1  # Bearish hazırlık
                else:
                    # Büyük hacim + büyük fiyat hareketi = Pump/Dump
                    if price_change > 0:
                        whale_data['type'] = 'PUMP'
                        whale_data['direction'] = 1
                    else:
                        whale_data['type'] = 'DUMP'
                        whale_data['direction'] = -1
                
                # Güven skoru
                whale_data['confidence'] = min(1.0, volume_ratio / 5.0)  # Max 5x = %100 güven
                
                # Whale aktivitesini kaydet
                self.recent_whale_activities.append({
                    'symbol': symbol,
                    'type': whale_data['type'],
                    'volume_spike': volume_ratio,
                    'direction': whale_data['direction'],
                    'timestamp': datetime.datetime.now()
                })
                
                # Geçmiş temizliği
                if len(self.recent_whale_activities) > self.max_whale_history:
                    self.recent_whale_activities = self.recent_whale_activities[-self.max_whale_history:]
                
                logger.info(f"🐋 WHALE TESPİT: {symbol} | {whale_data['type']} | Hacim: {volume_ratio:.1f}x | Fiyat: {price_change:+.2f}%")
            
            return whale_data
            
        except Exception as e:
            logger.debug(f"Whale detection hatası {symbol}: {e}")
            return whale_data
    
    def _get_whale_consensus(self, signal_direction: int) -> Tuple[bool, float]:
        """
        Son whale aktivitelerine göre sinyal yönünün uyumunu kontrol et.
        Returns: (uyumlu_mu, bonus_multiplier)
        """
        try:
            if not self.recent_whale_activities:
                return True, 1.0
            
            # Son 5 dakikadaki whale aktiviteleri
            recent_cutoff = datetime.datetime.now() - datetime.timedelta(minutes=5)
            recent_whales = [
                w for w in self.recent_whale_activities 
                if w['timestamp'] > recent_cutoff
            ]
            
            if not recent_whales:
                return True, 1.0
            
            # Aynı yönde whale sayısı
            same_direction = sum(1 for w in recent_whales if w['direction'] == signal_direction)
            opposite_direction = sum(1 for w in recent_whales if w['direction'] == -signal_direction)
            
            # Ters yönde daha fazla whale varsa dikkatli ol
            if opposite_direction > same_direction:
                return False, 0.7  # %30 ceza
            
            # Aynı yönde whale varsa bonus
            if same_direction > 0:
                bonus = 1.0 + (same_direction * 0.1)  # Her whale için %10 bonus
                return True, min(bonus, 1.5)  # Max %50 bonus
            
            return True, 1.0
            
        except Exception as e:
            logger.debug(f"Whale consensus hatası: {e}")
            return True, 1.0



    # ============================================================================
    # MEMORY OPTIMIZATION FUNCTIONS (v10.6 - Advanced Memory Management)
    # ============================================================================
    
    def _cleanup_mtf_caches(self):
        """Multi-timeframe cache'leri temizle - LRU algoritması"""
        try:
            cleaned = 0
            for cache_name, cache in [
                ('15m', self.kline_cache_15m),
                ('1h', self.kline_cache_1h),
                ('4h', self.kline_cache_4h)
            ]:
                current_size = len(cache)
                if current_size > self.max_mtf_cache_size:
                    # En eski %30'u sil (LRU)
                    items_to_remove = int(current_size * 0.3)
                    # Dict'ten ilk N elemanı sil (eski olanlar)
                    symbols_to_remove = list(cache.keys())[:items_to_remove]
                    for symbol in symbols_to_remove:
                        del cache[symbol]
                        cleaned += 1
                    logger.debug(f"🧹 {cache_name} cache temizlendi: {items_to_remove} sembol silindi")
            
            if cleaned > 0:
                logger.info(f"💾 Multi-timeframe cache'ler temizlendi: {cleaned} entry silindi")
        except Exception as e:
            logger.error(f"MTF cache temizlik hatası: {e}")
    
    def _cleanup_feature_cache(self):
        """Feature cache'i LRU bazlı temizle"""
        try:
            if len(self.feature_cache) > 100:  # Max 100 sembol
                # Basit LRU: İlk %30'u sil
                items_to_remove = int(len(self.feature_cache) * 0.3)
                symbols_to_remove = list(self.feature_cache.keys())[:items_to_remove]
                for symbol in symbols_to_remove:
                    del self.feature_cache[symbol]
                
                if items_to_remove > 0:
                    logger.debug(f"🧹 Feature cache temizlendi: {items_to_remove} feature silindi")
        except Exception as e:
            logger.error(f"Feature cache temizlik hatası: {e}")
    
    def _cleanup_depth_cache(self):
        """Depth cache'i yönet - Max 100 sembol"""
        try:
            if len(self.depth_cache) > 100:  # 50 → 100
                # LRU: En eski %30'u sil
                items_to_remove = int(len(self.depth_cache) * 0.3)
                symbols_to_remove = list(self.depth_cache.keys())[:items_to_remove]
                for symbol in symbols_to_remove:
                    del self.depth_cache[symbol]
                logger.debug(f"🧹 Depth cache temizlendi: {items_to_remove} sembol silindi")
        except Exception as e:
            logger.error(f"Depth cache temizlik hatası: {e}")
    
    def _cleanup_signal_locks(self):
        """Eski signal lock'ları temizle (1 saatlik)"""
        try:
            current_time = datetime.datetime.now()
            old_locks = set()
            for lock_key in self.signal_lock:
                symbol, lock_time = lock_key
                # 1 saatten eski lock'ları bul
                if (current_time - lock_time).total_seconds() > 3600:
                    old_locks.add(lock_key)
            
            # Eski lock'ları sil
            for lock in old_locks:
                self.signal_lock.discard(lock)
            
            if old_locks:
                logger.debug(f"🧹 {len(old_locks)} eski signal lock temizlendi")
        except Exception as e:
            logger.error(f"Signal lock temizlik hatası: {e}")
    
    def _cleanup_momentum_history(self):
        """Eski momentum kayıtlarını temizle (5 dakikalık)"""
        try:
            current_time = datetime.datetime.now()
            # 5 dakikadan eski momentum kayıtlarını filtrele
            old_count = len(self.recent_momentum)
            self.recent_momentum = [
                m for m in self.recent_momentum 
                if (current_time - m['timestamp']).total_seconds() < self.momentum_cluster_window
            ]
            cleaned = old_count - len(self.recent_momentum)
            if cleaned > 0:
                logger.debug(f"🧹 {cleaned} eski momentum kaydı temizlendi")
        except Exception as e:
            logger.error(f"Momentum temizlik hatası: {e}")
    
    def _cleanup_processed_mums(self):
        """Processed mums set'ini optimize et - %50'de başla"""
        try:
            current_size = len(self.processed_mums)
            # %50 dolmuşsa temizle (250 limit yerine)
            if current_size > self.max_processed_mums * 0.5:
                # En eski %40'ı sil
                items_to_remove = int(current_size * 0.4)
                # Set'i listeye çevir, ilk N elemanı sil
                mums_list = list(self.processed_mums)
                for mum_id in mums_list[:items_to_remove]:
                    self.processed_mums.discard(mum_id)
                logger.debug(f"🧹 {items_to_remove} eski mum ID'si temizlendi")
        except Exception as e:
            logger.error(f"Processed mums temizlik hatası: {e}")
    
    def _perform_aggressive_gc(self):
        """Agresif garbage collection - Memory threshold'a göre"""
        try:
            memory_usage = self._get_memory_usage()
            
            if memory_usage > self.ram_critical_threshold:  # %75+
                # Kritik - Full GC (generation 2)
                logger.warning(f"🚨 KRİTİK RAM: %{memory_usage:.1f} - Full GC başlatılıyor...")
                collected = gc.collect(generation=2)
                logger.info(f"🗑️ Full GC tamamlandı: {collected} nesne toplandı")
                
                # Ekstra temizlik
                self.kline_data_cache.cleanup()
                self._cleanup_mtf_caches()
                self._cleanup_feature_cache()
                
            elif memory_usage > self.ram_warning_threshold:  # %60+
                # Uyarı - Incremental GC (generation 1)
                logger.warning(f"⚠️ YÜKSEK RAM: %{memory_usage:.1f} - Incremental GC başlatılıyor...")
                collected = gc.collect(generation=1)
                logger.debug(f"🗑️ Incremental GC: {collected} nesne toplandı")
            else:
                # Normal - Minimal GC (generation 0)
                collected = gc.collect(generation=0)
                logger.debug(f"🗑️ Minimal GC: {collected} nesne toplandı")
            
            # GC sonrası bellek kullanımını raporla
            new_memory = self._get_memory_usage()
            if memory_usage > new_memory:
                freed_mb = (memory_usage - new_memory) / 100 * self.process.memory_info().rss / (1024**2)
                logger.info(f"✅ GC kazanç: %{memory_usage:.1f} → %{new_memory:.1f} (~{freed_mb:.1f} MB serbest bırakıldı)")
        
        except Exception as e:
            logger.error(f"GC hatası: {e}")
    
    async def _perform_memory_cleanup(self):
        """Master cleanup fonksiyonu - Tüm cache'leri ve belleği optimize et"""
        try:
            current_time = datetime.datetime.now().timestamp()
            
            # Dinamik interval kontrolü
            memory_usage = self._get_memory_usage()
            if memory_usage > 50:  # %50+ ise sık temizle
                cleanup_interval = 30  # 30 saniye
            else:
                cleanup_interval = 120  # 2 dakika
            
            # Son temizlikten bu kadar süre geçmemişse skip
            if current_time - self.last_memory_cleanup < cleanup_interval:
                return
            
            logger.debug(f"🧹 Bellek temizliği başlatılıyor... (Mevcut RAM: %{memory_usage:.1f})")
            
            # 1. Multi-timeframe cache'ler
            self._cleanup_mtf_caches()
            
            # 2. Feature cache
            self._cleanup_feature_cache()
            
            # 3. Depth cache
            self._cleanup_depth_cache()
            
            # 4. Signal locks
            self._cleanup_signal_locks()
            
            # 5. Momentum history
            self._cleanup_momentum_history()
            
            # 6. Processed mums
            self._cleanup_processed_mums()
            
            # 7. Ana kline cache (OptimizedDataCache kendi cleanup'ını yapıyor)
            self.kline_data_cache.cleanup()
            
            # 8. Signal history limiti kontrol et
            if len(self.signal_history) > self.max_signal_history:
                excess = len(self.signal_history) - self.max_signal_history
                self.signal_history = self.signal_history[excess:]
                logger.debug(f"🧹 Signal history temizlendi: {excess} eski sinyal silindi")
            
            # 9. Agresif GC (memory threshold'a göre)
            self._perform_aggressive_gc()
            
            self.last_memory_cleanup = current_time
            
            # Temizlik sonrası rapor
            new_memory = self._get_memory_usage()
            logger.info(f"✅ Bellek temizliği tamamlandı | RAM: %{new_memory:.1f} | Caches: 5m={len(self.kline_data_cache._cache)}, 15m={len(self.kline_cache_15m)}, 1h={len(self.kline_cache_1h)}, 4h={len(self.kline_cache_4h)}")
            
        except Exception as e:
            logger.error(f"Master cleanup hatası: {e}")

    # ============================================================================
    # END OF MEMORY OPTIMIZATION FUNCTIONS
    # ============================================================================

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
                
                # ADIM 1: DI+ ve DI- Hesaplama (Trend Yönü İçin)
                plus_di = talib.PLUS_DI(high, low, close, timeperiod=14)
                minus_di = talib.MINUS_DI(high, low, close, timeperiod=14)
                features['plus_di'] = float(plus_di[-1]) if not np.isnan(plus_di[-1]) else 0.0
                features['minus_di'] = float(minus_di[-1]) if not np.isnan(minus_di[-1]) else 0.0
            except:
                features['adx_14'] = 25.0
                features['plus_di'] = 0.0
                features['minus_di'] = 0.0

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

            # Price Changes - ANALİZ İÇİN ÖNEMLİ
            try:
                price_change_5m = (float(close[-1]) - float(close[-2])) / float(close[-2]) * 100 if len(close) > 1 else 0.0
                features['price_change_5m'] = price_change_5m
                
                # price_change_15m: Win'de +0.49%, Loss'ta +0.02% (analiz bulgusu)
                if len(close) >= 4:
                    price_change_15m = (float(close[-1]) - float(close[-4])) / float(close[-4]) * 100
                    features['price_change_15m'] = price_change_15m
                else:
                    features['price_change_15m'] = 0.0
            except:
                features['price_change_5m'] = 0.0
                features['price_change_15m'] = 0.0

            # Stoch RSI - DOĞRU FORMÜL (14 periyot RSI'ın Stochastic'i)
            try:
                rsi_series = talib.RSI(close, timeperiod=14)
                if len(rsi_series) >= 14:
                    # Son 14 RSI değerinin min-max'ına göre normalize et
                    rsi_window = rsi_series[-14:]
                    rsi_min = np.nanmin(rsi_window)
                    rsi_max = np.nanmax(rsi_window)
                    current_rsi = rsi_series[-1]
                    
                    if rsi_max - rsi_min > 0:
                        stoch_rsi_k = ((current_rsi - rsi_min) / (rsi_max - rsi_min)) * 100
                        features['stoch_rsi_k'] = float(max(0, min(100, stoch_rsi_k)))
                    else:
                        features['stoch_rsi_k'] = 50.0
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
            
            # price_change_15m feature'ı ekle (analiz için önemli ama AI modelinde yok)
            if 'price_change_15m' not in features:
                features['price_change_15m'] = 0.0

            # --- BOTSON 2.0: Market Regime & SMC ---
            try:
                # 1. Market Regime
                regime_str = self.regime_detector.detect_regime(df)
                
                # Map to existing Enum
                regime_mapping = {
                    'TRENDING_BULL': MarketRegime.BULL,
                    'TRENDING_BEAR': MarketRegime.BEAR,
                    'RANGING': MarketRegime.SIDEWAYS,
                    'HIGH_VOLATILITY': MarketRegime.VOLATILE
                }
                self.market_regime = regime_mapping.get(regime_str, MarketRegime.SIDEWAYS)
                
                # Numeric feature for AI
                regime_numeric_map = {'TRENDING_BULL': 2, 'TRENDING_BEAR': -2, 'RANGING': 0, 'HIGH_VOLATILITY': 1}
                features['market_regime'] = regime_numeric_map.get(regime_str, 0)
                
                # 2. SMC Analysis
                obs = self.smc_analyzer.find_order_blocks(df)
                grab = self.smc_analyzer.check_liquidity_grab(df)
                
                # SMC Features
                last_close = float(close[-1])
                
                # Distance to nearest Bullish OB (Support)
                if obs['bullish']:
                    nearest_ob = min(obs['bullish'], key=lambda x: abs(last_close - x['top']))
                    features['dist_to_bull_ob'] = (last_close - nearest_ob['top']) / nearest_ob['top'] * 100
                else:
                    features['dist_to_bull_ob'] = 99.9
                    
                # Distance to nearest Bearish OB (Resistance)
                if obs['bearish']:
                    nearest_ob = min(obs['bearish'], key=lambda x: abs(last_close - x['bottom']))
                    features['dist_to_bear_ob'] = (nearest_ob['bottom'] - last_close) / last_close * 100
                else:
                    features['dist_to_bear_ob'] = 99.9

                # Liquidity Grab
                features['liquidity_grab'] = 1 if grab == 'BULLISH_GRAB' else (-1 if grab == 'BEARISH_GRAB' else 0)
                
            except Exception as e:
                logger.error(f"SMC/Regime calculation error: {e}")

            
            features_series = pd.Series(features)
            features_series.name = symbol
            
            return features_series
            
        except Exception as e:
            logger.error(f"Özellik hesaplama hatası {symbol}: {e}")
            return None

    def _calculate_quality_score(self, features: pd.Series) -> float:
        """
        AKILLI SKOR SİSTEMİ (Smart Score)
        Config'den gelen ağırlıklara göre dinamik puanlama yapar.
        """
        score = 100.0 # Başlangıç puanı (Kredi sistemi)
        
        settings = self.config.get('smart_score_settings', {})
        
        # --- ADIM 3: İNDİKATÖR KOMBİNASYON MANTIĞI (CONFLUENCE) ---
        
        # 1. RSI & Bollinger Uyumsuzluğu
        rsi = features.get('rsi_14', 50)
        bb_width = features.get('bb_width', 0)
        
        # Confluence Bonus: RSI Extreme + Volatility Expansion
        if (rsi > 70 or rsi < 30) and bb_width > self.MAX_BB_WIDTH * 0.8:
            score += 15
        
        # 2. Stoch Filter (Trend Yönlü)
        stoch_k = features.get('stoch_k', 50)
        stoch_d = features.get('stoch_d', 50)
        
        if features.get('adx_14', 0) > 25: # Trend varsa
             # Trend yönü DI'dan anlaşılır ama simple check:
             # StochK ve D 20'nin altındaysa ve K > D ise (Alış Sinyali)
             if stoch_k < 20 and stoch_d < 20 and stoch_k > stoch_d:
                 score += 10
             # StochK ve D 80'in üzerindeyse ve K < D ise (Satış Sinyali)
             elif stoch_k > 80 and stoch_d > 80 and stoch_k < stoch_d:
                 score += 10
        
        # 3. Hacim Onayı (Volume Confirmation)
        vol_ratio = features.get('volume_ratio', 1.0)
        if vol_ratio > 1.5:
            score += 15 # Volume Spike
        elif vol_ratio < 0.8:
            score -= 20 # Düşük hacim = Güvensiz sinyal
            
        # 4. Volatilite Cezası
        atr_pct = features.get('atr_pct', 0)
        if atr_pct > self.MAX_ATR_PERCENT:
             score -= 15
        
        # 5. Price Change Momentum
        pc_5m = features.get('price_change_5m', 0)
        if abs(pc_5m) > 1.0: # Güçlü momentum
            score += 10

        return max(0.0, min(100.0, score))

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

    def _get_symbol_direction(self, symbol_data: Optional[pd.DataFrame]) -> Optional[int]:
        """Bir sembolün son hareket yönünü döndürür: 1=Yükseliş, -1=Düşüş, None=Bilinmiyor"""
        try:
            if symbol_data is None or len(symbol_data) < 2:
                return None
            
            close_values = symbol_data['close'].values
            if len(close_values) < 2:
                return None
            
            # Son 2 mumun ortalaması ile önceki 2 mumun ortalamasını karşılaştır
            recent_avg = np.mean(close_values[-2:])
            previous_avg = np.mean(close_values[-4:-2]) if len(close_values) >= 4 else close_values[-2]
            
            if recent_avg > previous_avg * 1.001:  # %0.1'den fazla yükseliş
                return 1
            elif recent_avg < previous_avg * 0.999:  # %0.1'den fazla düşüş
                return -1
            return 0  # Nötr
        except Exception as e:
            logger.debug(f"Symbol yön belirleme hatası: {e}")
            return None
    
    def _get_btc_direction(self) -> Optional[int]:
        """BTC'nin son hareket yönünü döndürür"""
        return self._get_symbol_direction(self.btc_5m_data)
    
    def _check_multi_symbol_correlation(self, symbol: str, prediction: int) -> Tuple[bool, str]:
        """Multi-symbol correlation kontrolü - BTC, ETH, BNB ile korelasyon"""
        try:
            # BTC kontrolü (zaten var)
            btc_direction = self._get_btc_direction()
            
            # ETH kontrolü
            eth_direction = self._get_symbol_direction(self.eth_5m_data)
            
            # BNB kontrolü
            bnb_direction = self._get_symbol_direction(self.bnb_5m_data)
            
            # Consensus hesapla
            directions = [d for d in [btc_direction, eth_direction, bnb_direction] if d is not None]
            
            if len(directions) < 2:  # Yeterli veri yok
                return True, "Yetersiz major coin verisi"
            
            # Prediction'ı direction'a çevir (1=BUY -> 1, 2=SELL -> -1)
            signal_direction = 1 if prediction == 1 else -1
            
            # Aynı yönde hareket eden major coin sayısı
            same_direction = sum(1 for d in directions if d == signal_direction)
            consensus_ratio = same_direction / len(directions)
            
            # %50'den fazla major coin aynı yönde ise OK
            if consensus_ratio >= 0.5:
                if consensus_ratio >= 0.75:
                    logger.debug(f"🔥 Güçlü major coin consensus: {symbol} | {consensus_ratio*100:.0f}% aynı yönde")
                return True, f"Major coin consensus: {consensus_ratio*100:.0f}%"
            else:
                # %50'den az aynı yönde - Veto
                logger.debug(f"⚠️ Zayıf major coin consensus: {symbol} | Sadece {consensus_ratio*100:.0f}% aynı yönde")
                return False, f"Major coin consensus yetersiz: {consensus_ratio*100:.0f}% (min: 50%)"
        
        except Exception as e:
            logger.debug(f"Multi-symbol correlation hatası: {e}")
            return True, "Hata - veto yapılmadı"

    def _apply_advanced_filters(self, symbol: str, features: pd.Series, prediction: int) -> Tuple[bool, str]:
        """
        AKILLI FİLTRE SİSTEMİ (Smart Filter - Soft Veto)
        Katı kurallar yerine puanlama sistemi kullanır.
        """
        try:
            # 1. Önce Kalite Puanını Hesapla
            quality_score = self._calculate_quality_score(features)
            
            # 2. Kritik Hard Veto Kuralları (Bunlar hala katı olmalı ama çok geniş tutulmalı)
            # Örn: Çok aşırı volatilite veya çok ters trend
            
            # ADIM 1: TREND FİLTRESİ VE REJİM TESPİTİ (Hard Veto)
            adx = features.get('adx_14', 0)
            plus_di = features.get('plus_di', 0)
            minus_di = features.get('minus_di', 0)
            
            # Rejimleri Tanımla (40'a yükseltildi - daha az veto)
            is_strong_bull = (adx > 40 and plus_di > minus_di)
            is_strong_bear = (adx > 40 and minus_di > plus_di)
            is_sideways = (adx < 20)
            
            # Veto Kuralları ("THE TREND IS GOD")
            if is_strong_bull and prediction == 2: # BULL Piyasada SHORT Yasak
                return False, f"STRONG BULL Yasaklı İşlem (ADX:{adx:.1f} +DI>{minus_di:.1f})"
                
            if is_strong_bear and prediction == 1: # BEAR Piyasada LONG Yasak
                return False, f"STRONG BEAR Yasaklı İşlem (ADX:{adx:.1f} -DI>{plus_di:.1f})"
            
            # Yan Giden Piyasa (Sideways) Kontrolü
            # Sideways'de sadece Mean Reversion (RSI Extreme) izin verilmeli
            if is_sideways:
                features['market_regime_desc'] = "SIDEWAYS"
                # Sideways'de ek bir ceza yok, ama ödül de yok.
            
            # ATR Kontrolü (Dinamik Eşik)
            atr_pct = features.get('atr_pct', 0)
            if atr_pct > 3.0: # %3'ten büyük mum riskli (Analyst Rule)
                # Hard block yerine position size reducing tercih edilebilir ama burada hard limit konmuş.
                return False, f"ATR Aşırı Yüksek (%{atr_pct:.2f} > 3.0) - Güvensiz"
            
            # 2. Kritik Hard Veto Kuralları (Eski kurallar)
                
            # 3. Yön Kontrolü (Directional Check)
            # Sinyal yönü ile indikatör uyumsuzluğu varsa puan kır, hemen reddetme (Soft Veto)
            
            penalty_reason = []
            
            # Trend Uyumsuzluğu
            adx = features.get('adx_14', 0)
            ema_12_dist = features.get('ema_12_dist', 0)
            if adx > 25:
                if prediction == 1 and ema_12_dist < -0.5: # Güçlü trendde çok aşağıda
                     quality_score -= 20
                     penalty_reason.append("Trend Ters")
                elif prediction == 2 and ema_12_dist > 0.5:
                     quality_score -= 20
                     penalty_reason.append("Trend Ters")
                     
            # RSI Uyumsuzluğu
            rsi = features.get('rsi_14', 50)
            if prediction == 1 and rsi > 75: # Alım için RSI çok yüksek
                quality_score -= 15
                penalty_reason.append("RSI Yüksek")
            elif prediction == 2 and rsi < 25: # Satım için RSI çok düşük
                quality_score -= 15
                penalty_reason.append("RSI Düşük")

            # --- BOTSON 2.0: Regime & SMC Filters ---
            
            # Regime Filter
            regime = features.get('market_regime', 0)
            if regime == 2: # TRENDING_BULL
                if prediction == 2: # SELL
                    quality_score -= 30
                    penalty_reason.append("Trend Bullish (No Short)")
                elif prediction == 1: # BUY
                    quality_score += 10 # Trend Following Bonus
                    
            elif regime == -2: # TRENDING_BEAR
                if prediction == 1: # BUY
                    quality_score -= 30
                    penalty_reason.append("Trend Bearish (No Long)")
                elif prediction == 2: # SELL
                    quality_score += 10
                    
            elif regime == 1: # HIGH_VOLATILITY
                quality_score -= 10
                penalty_reason.append("High Volatility Regime")

            # SMC Filter
            grab = features.get('liquidity_grab', 0)
            if grab == 1 and prediction == 1: # Bullish Grab + Buy
                quality_score += 25
                penalty_reason.append("🔥 Bullish Liquidity Grab")
            elif grab == -1 and prediction == 2: # Bearish Grab + Sell
                quality_score += 25
                penalty_reason.append("🔥 Bearish Liquidity Grab")
                
            # OB Confluence
            dist_bull_ob = features.get('dist_to_bull_ob', 100)
            dist_bear_ob = features.get('dist_to_bear_ob', 100)
            
            if prediction == 1 and dist_bull_ob < 0.5:
                quality_score += 15
                penalty_reason.append("Bullish OB Support")
            elif prediction == 2 and dist_bear_ob < 0.5:
                quality_score += 15
                penalty_reason.append("Bearish OB Resistance")
                
            # 4. SON KARAR
            min_score = self.config.get('filters', {}).get('MIN_SMART_SCORE', 60)
            
            if quality_score >= min_score:
                return True, f"Smart Score Onaylandı: {quality_score:.0f} (Min: {min_score}) | {', '.join(penalty_reason)}"
            else:
                return False, f"Düşük Kalite Puanı: {quality_score:.0f} < {min_score} | Sebepler: {', '.join(penalty_reason)}"
        
        except Exception as e:
            logger.error(f"Smart Filter Hatası: {e}")
            return False, f"Hata oluştu, risk alınamaz: {e}" # Fail-Safe: Hata durumunda reddet

    def _calculate_risk_parameters(self, priority: SignalPriority, entry_price: float, atr_value: float = None) -> Tuple[float, float]:
            """
            ADIM 2: DİNAMİK RİSK YÖNETİMİ (ATR Based SL/TP)
            """
            
            # Varsayılanlar
            sl_distance = entry_price * 0.01
            tp_distance = entry_price * 0.015
            
            # ATR varsa Dinamik Hesapla
            if atr_value is not None and atr_value > 0:
                # Analyst Rule: SL = ATR * 2.5
                sl_distance = atr_value * 2.5
                
                # Analyst Rule: TP = Risk:Reward 1:2 (TP = SL * 2)
                tp_distance = sl_distance * 2.0
                
            # Priority'e göre fine-tune
                if priority == SignalPriority.HIGH:
                    tp_distance *= 1.2 # High priority'de TP'yi uzat
                
                # CRITICAL SAFETY: Minimum %0.5 Stop Loss ZORUNLU
                min_sl_dist = entry_price * 0.005
                if sl_distance < min_sl_dist:
                    logger.warning(f"⚠️ ATR SL çok dar ({sl_distance:.4f}), min %0.5'e yükseltildi.")
                    sl_distance = min_sl_dist

                # Max SL Check (Config'den gelen max % stop loss)
                max_sl_pct = self.SL_PCT_LOW / 100.0 if self.SL_PCT_LOW else 0.02
                max_sl_dist = entry_price * max_sl_pct
                
                if sl_distance > max_sl_dist:
                    sl_distance = max_sl_dist
                    # TP must adjust to maintain R:R
                    tp_distance = sl_distance * 1.5

                logger.debug(f"📏 ATR Dynamic Risk: SL={sl_distance:.4f} ({sl_distance/entry_price*100:.2f}%), TP={tp_distance:.4f} ({tp_distance/entry_price*100:.2f}%)")
                
                return sl_distance, tp_distance
            
            # ATR yoksa eski yüzde bazlı sistem (Fallback)
            if priority == SignalPriority.LOW:
                tp_percent = self.TP_PCT_LOW
                sl_percent = self.SL_PCT_LOW
            elif priority == SignalPriority.MEDIUM:
                tp_percent = self.TP_PCT_MEDIUM
                sl_percent = self.SL_PCT_MEDIUM
            else: # HIGH
                tp_percent = self.TP_PCT_HIGH
                sl_percent = self.SL_PCT_HIGH

            sl_distance = entry_price * (sl_percent / 100.0)
            tp_distance = entry_price * (tp_percent / 100.0)
            
            return sl_distance, tp_distance

    async def _send_advanced_signal(self, symbol: str, signal_type: str, entry_price: float, 
                                   confidence: float, priority: SignalPriority, features: pd.Series,
                                   quality_score: float, position_size: float = 1.0,
                                   mtf_consensus: int = 0, mtf_strength: float = 0.0,
                                   is_sniper: bool = False, is_shadow: bool = False):
        """
        🏛️ THE COUNCIL OF BRAINS (Deep Ensemble Logic) 🏛️
        
        Sinyal gönderme süreci artık 4 aşamalı bir "Konsey" tarafından yönetilir.
        
        HİYERARŞİ:
        1. ROOKIE (Proposer): Teknik Analiz & ML (Sinyali önerir)
        2. GATEKEEPER (GodMode): Geçmiş Performans & Rejim (Veto hakkı var)
        3. TACTICIAN (UltraFast): Momentum & Taktik (Pozisyonu ayarlar)
        4. JUDGE (NexusAI): Yüksek Güvenilirlik Kontrolü (Son sözü söyler)
        """
        try:
            god_mode_config = self.config.get('strategy', {}).get('god_mode', {})
            council_log = []
            
            # --- 0. PRE-COUNCIL CHECKS (Basic Safety) ---
            regime = str(self.market_regime.value).upper() if hasattr(self.market_regime, 'value') else str(self.market_regime).upper()
            
            # Nötr Piyasada Satış Yasağı (User Config)
            if signal_type == 'SELL' and not is_shadow:
                if self.DISABLE_SELL_IN_NEUTRAL and ('SIDEWAYS' in regime or 'NEUTRAL' in regime):
                    logger.info(f"🚫 PRE-COUNCIL VETO: SideWays piyasada SELL yasak.")
                    return False
            
            # --- 1. THE PROPOSER (ML & FreqAI) ---
            # Zaten bu fonksiyona gelen sinyal "Proposer" tarafından önerilmiş sayılır.
            council_log.append(f"1️⃣ PROPOSER (ML): {signal_type} @ {confidence*100:.0f}% (Score: {quality_score:.0f})")
            
            
            # --- 2. THE GATEKEEPER (GodMode Brain v2 - Context Aware) ---
            validated_confidence = confidence
            gatekeeper_approved = True
            gatekeeper_reason = "Disabled"
            
            if god_mode_config.get('enabled', False) and not is_shadow:
                should_take, reason, adjusted_conf = self.god_brain.should_take_signal({
                    'direction': signal_type,
                    'confidence': confidence,
                    'market_regime': regime,
                    'quality_score': quality_score
                })
                
                gatekeeper_reason = reason
                if not should_take:
                    logger.info(f"🧠 GATEKEEPER VETO: {symbol} | {reason}")
                    return False
                
                validated_confidence = adjusted_conf
                council_log.append(f"2️⃣ GATEKEEPER (Context): APPROVED ({validated_confidence*100:.0f}%) - {reason}")
            else:
                council_log.append("2️⃣ GATEKEEPER: Pasif")

            
            # --- 3. THE TACTICIAN (UltraFast Brain - Position Sizing) ---
            # Ultra Brain reddetmez, sadece pozisyonu küçültür veya büyütür
            ultra_decision = self.ultra_brain.decide({
                'direction': signal_type,
                'confidence': validated_confidence,
                'quality_score': quality_score,
                'features': features.to_dict() if hasattr(features, 'to_dict') else dict(features),
                'market_regime': regime,
                'symbol': symbol
            })
            
            # Apply Tactician's adjustments
            final_confidence = ultra_decision['adjusted_confidence']
            position_size = position_size * ultra_decision['position_size_multiplier']
            
            # Taktiksel TP/SL çarpanları
            tactical_tp_mult = ultra_decision.get('adjusted_tp', 1.0) / self.TP_PCT_HIGH if ultra_decision.get('adjusted_tp') else 1.0
            tactical_sl_mult = ultra_decision.get('adjusted_sl', 1.0) / self.SL_PCT_HIGH if ultra_decision.get('adjusted_sl') else 1.0
            
            council_log.append(f"3️⃣ TACTICIAN (Momentum): Pos x{ultra_decision['position_size_multiplier']:.2f} - {ultra_decision.get('reasoning', '')}")

            
            # --- 4. THE JUDGE (NexusAI - LLM Verification) ---
            # Yargıç sadece yüksek güvenli sinyallerde (\"Ben çok eminim\" denilenlerde) devreye girer.
            # Düşük güvenli sinyaller (\"Ufak bir deneyelim\") Yargıç'ı meşgul etmez.
            
            judge_veto = False
            judge_reason = "Not Consulted"
            
            # NexusAI aktif mi ve sinyal yeterince güçlü mü?
            if self.nexus_ai.config.get('enabled', False) and final_confidence > 0.65 and not is_shadow:
                # Sadece güçlü sinyalleri sorgula
                nexus_result = await self.nexus_ai.analyze_signal(
                    features.to_dict() if hasattr(features, 'to_dict') else dict(features),
                    symbol,
                    signal_type,
                    final_confidence
                )
                
                # ⚠️ ÖĞRENME MODU: Veto yerine sadece confidence adjustment uygula
                # Beyin henüz öğrenme aşamasında - sinyalleri geçir, sonuçlardan öğren
                if not nexus_result['approved']:
                    # Veto yerine negatif confidence adjustment
                    final_confidence += nexus_result.get('confidence_adj', -0.05)
                    judge_reason = f"WARNING by NexusAI: {nexus_result['reasoning']}"
                    council_log.append(f"4️⃣ JUDGE (LLM): {judge_reason} (Veto → Warning)")
                else:
                    # Yargıç da onaylarsa güveni perçinle
                    final_confidence += nexus_result.get('confidence_adjustment', 0)
                    judge_reason = f"APPROVED by NexusAI: {nexus_result['reasoning']}"
                    council_log.append(f"4️⃣ JUDGE (LLM): {judge_reason}")
            elif self.nexus_ai.config.get('enabled', False):
                 council_log.append(f"4️⃣ JUDGE: Skipped (Conf {final_confidence:.2f} < 0.65)")
            else:
                 council_log.append("4️⃣ JUDGE: Pasif")
            
            
            # --- FINAL VERDICT --- (VETO DEVRE DIŞI)
            # if judge_veto:
            #     logger.info(f"🏛️ COUNCIL VETO ({symbol}): {judge_reason}")
            #     logger.info("\\n".join(["   " + l for l in council_log]))
            #     return False

            
            # ATR değerini al (volatility-based risk management için)
            atr_pct = features.get('atr_pct', 0)
            atr_value = None
            if atr_pct > 0 and entry_price > 0:
                atr_value = (atr_pct / 100) * entry_price
            
            # Risk parametreleri hesapla ve Taktisyen'in çarpanlarını uygula
            base_sl_dist, base_tp_dist = self._calculate_risk_parameters(priority, entry_price, atr_value)
            
            sl_distance = base_sl_dist * tactical_sl_mult
            tp_distance = base_tp_dist * tactical_tp_mult
            
            # --- SIGNAL EXECUTION --- (Logging and Saving)
            
            # Detailed Council Log
            logger.info("="*60)
            logger.info(f"🏛️ COUNCIL DECISION: {symbol} {signal_type} APPROVED")
            for log_line in council_log:
                logger.info(log_line)
            logger.info(f"🎯 EXECUTION: Size: {position_size:.2f}x | Conf: {final_confidence:.2f}")
            logger.info("="*60)
            
             # Position size'a göre TP/SL ayarla (daha büyük pozisyon = daha geniş TP/SL)
            if self.DYNAMIC_TPSL_ENABLED and position_size > 1.0:
                 # ... existing logic ...
                 pass # Logic kept inside calculate or applied here if mostly multiplicative
            
            # Position size'a göre TP/SL ayarla (daha büyük pozisyon = daha geniş TP/SL)
            # KULLANICI AYARINA GÖRE DİNAMİK TP/SL
            if self.DYNAMIC_TPSL_ENABLED and position_size > 1.0:
                factor = self.DYNAMIC_TPSL_FACTOR
                tp_distance = tp_distance * (1.0 + (position_size - 1.0) * factor)
                sl_distance = sl_distance * (1.0 + (position_size - 1.0) * (factor / 2.0)) # SL daha az esner
                logger.info(f"📏 Dinamik TP/SL Aktif: TP %{factor*100:.0f} genişletildi.")
            
            if signal_type == "BUY":
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:  # SELL
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance
            
            # Priority string değeri
            priority_str = priority.name
            
            # Risk yönetimi özelliklerini uygula
            use_trailing_stop = self.FILTER_RISK_MGT_ENABLED and self.TRAILING_STOP_ENABLED
            use_partial_tp = self.FILTER_RISK_MGT_ENABLED and self.PARTIAL_TP_ENABLED

            partial_tps = []
            if use_partial_tp:
                # 1. Config'deki detaylı ayarları kontrol et (Target/Amount çiftleri)
                filters_config = self.config.get('filters', {})
                detailed_partial_tp = False
                
                # 3 seviyeye kadar kontrol et
                for i in range(1, 4):
                    target = filters_config.get(f'PARTIAL_TP_{i}_TARGET')
                    amount = filters_config.get(f'PARTIAL_TP_{i}_AMOUNT')
                    
                    if target and amount:
                        detailed_partial_tp = True
                        target_price = entry_price * (1 + target / 100) if signal_type == "BUY" else entry_price * (1 - target / 100)
                        partial_tps.append({
                            'percent': amount,
                            'target': target,
                            'price': round(target_price, 6)
                        })
                
                # 2. Eğer detaylı ayar yoksa, string listesinden eşit böl
                if not detailed_partial_tp:
                    levels_str = filters_config.get('PARTIAL_TP_LEVELS_STR', "1.0, 1.5, 2.0")
                    try:
                        levels = sorted([float(x.strip()) for x in levels_str.split(',') if x.strip()])
                        if levels:
                            amount_per_level = int(100 / len(levels))
                            for level_target in levels:
                                target_price = entry_price * (1 + level_target / 100) if signal_type == "BUY" else entry_price * (1 - level_target / 100)
                                partial_tps.append({
                                    'percent': amount_per_level, 
                                    'target': level_target,
                                    'price': round(target_price, 6)
                                })
                            logger.info(f"🍰 Partial TP Yapılandırıldı (Basit): {levels}")
                    except Exception as e:
                        logger.error(f"Partial TP parse hatası: {e}")
                else:
                    logger.info(f"🍰 Partial TP Yapılandırıldı (Detaylı): {len(partial_tps)} seviye")

            # Sinyal verisi
            signal_data = {
                "symbol": symbol,
                "signal_type": signal_type,
                "strategy": f"ADAPTIVE_MTF_v11_{priority_str}",
                "strength": priority.value,
                "entry_price": entry_price,
                "tp_price": round(tp_price, 6),
                "sl_price": round(sl_price, 6),
                "confidence": confidence,
                "timestamp": datetime.datetime.now(datetime.timezone.utc),
                "market_regime": self.market_regime.value,
                "global_sentiment": self.global_sentiment,
                "priority": priority_str,
                "quality_score": quality_score,
                "position_size": position_size,
                "mtf_consensus": mtf_consensus,
                "mtf_strength": mtf_strength,
                "partial_tps": partial_tps,
                "trailing_stop_enabled": use_trailing_stop,
                "trailing_stop_activation": self.TRAILING_STOP_ACTIVATION if use_trailing_stop else 0,
                "trailing_stop_distance": self.TRAILING_STOP_DISTANCE if use_trailing_stop else 0,
                # KADEMELİ TRAILING STOP
                "stepped_trailing_enabled": self.config.get('filters', {}).get('STEPPED_TRAILING_ENABLED', False),
                "stepped_levels": self.config.get('filters', {}).get('STEPPED_TRAILING_LEVELS', "1.0, 1.2, 1.5"),
                "features": features.to_dict() if hasattr(features, 'to_dict') else features,
                "is_shadow": is_shadow,
                "is_sniper": is_sniper
            }
            
            await self.new_signal_db_queue.put(signal_data)
            return True  # Sinyal başarıyla gönderildi
            
            # Loglama
            log_msg = (f"🔥 {priority_str} SİNYAL | {symbol} {signal_type} | "
                      f"Güven: {confidence*100:.1f}% | Kalite: {quality_score:.0f} | "
                      f"Fiyat: {entry_price:.4f}")
            
            logger.info("="*60)
            logger.info(log_msg)
            logger.info(f"Piyasa: {self.market_regime.value} | Rejim: {self.global_sentiment}")
            logger.info("="*60)
            
            self._send_to_gui("focus", {"status": log_msg})
            #self._send_to_gui("signals", signal_data)
            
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

    def _predict_ai(self, features_row: pd.Series, symbol: str = None) -> Tuple[Optional[int], float]:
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
                
                if self.model_rf:
                    proba_rf = self.model_rf.predict_proba(X_scaled_df)
                    # Ensemble - Weighted Voting (Original)
                    weights = np.array([0.4, 0.4, 0.2])  # LGBM, XGB, RF
                    avg_proba = (weights[0] * proba_lgbm + weights[1] * proba_xgb + weights[2] * proba_rf)
                else:
                    # Ensemble - Weighted Voting (No RF)
                    weights = np.array([0.5, 0.5])  # LGBM, XGB
                    avg_proba = (weights[0] * proba_lgbm + weights[1] * proba_xgb)
            
            prediction = np.argmax(avg_proba[0])
            confidence = avg_proba[0][prediction]

            # === FreqAI Integration ===
            if symbol and hasattr(self, 'freqai_adapter') and self.freqai_adapter:
                try:
                    # FreqAI expects DataFrame, reuse logic if possible or pass passed DataFrame
                    freqai_res = self.freqai_adapter.predict(symbol, features_df)
                    f_pred = freqai_res['prediction']
                    f_conf = freqai_res['confidence']
                    f_di = freqai_res['di_value']
                    f_boost = freqai_res.get('trade_history_boost', 0.0)  # NEW: Trade history boost
                    
                    # DI Threshold Check
                    di_threshold = self.freqai_adapter.di_threshold if hasattr(self.freqai_adapter, 'di_threshold') else 0.5
                    
                    if f_conf > 0:
                        boost_str = f", TradeBoost={f_boost:+.2f}" if f_boost != 0 else ""
                        logger.info(f"🧠 FreqAI {symbol}: Pred={f_pred}, Conf={f_conf:.2f}, DI={f_di:.2f}{boost_str}")
                        
                        if f_di < di_threshold:
                            # Low DI (Good Data Similarity)
                            if f_pred == prediction:
                                # Strong Confirmation
                                confidence = min(0.99, confidence + (f_conf * 0.15))
                                logger.info(f"✅ FreqAI Confirmation: Boosting confidence to {confidence:.2f}")
                            else:
                                # Disagreement but data is familiar (Low DI)
                                # Reduce confidence of original?
                                confidence = confidence * 0.85
                                logger.info(f"⚖️ FreqAI Disagreement (Low DI): Reducing confidence to {confidence:.2f}")
                        else:
                            # High DI (Unknown Territory)
                            # Penalty for uncertainty
                            penalty = 0.9 if f_di < (di_threshold * 1.5) else 0.7
                            confidence = confidence * penalty
                            logger.info(f"⚠️ FreqAI High DI ({f_di:.2f}): Reducing confidence by factor {penalty}")

                except Exception as e:
                    logger.error(f"FreqAI processing error: {e}")
            
            # === MARKET INTELLIGENCE: FUNDING RATE + OI + L/S RATIO + FEAR & GREED ===
            # Profesyonel seviye piyasa istihbaratı analizi
            # Bu bölüm şunları yapar:
            # 1. Funding Rate'i kontrol eder - Yüksek pozitif = SHORT avantajı
            # 2. Open Interest değişimini analiz eder - Squeeze tespiti
            # 3. Long/Short Ratio'yu değerlendirir - Contrarian sinyaller
            # 4. Fear & Greed Index'i uygular - Extreme seviyelerden kar et
            if symbol and hasattr(self, 'market_intel') and self.market_intel:
                try:
                    # Cache'den al (async çağrı yapmadan)
                    intel = self.market_intel.get_cached(symbol)
                    if intel:
                        # Sinyal yönüne göre ayarlama hesapla
                        adjustment = intel.get_signal_adjustment()
                        
                        if prediction == 1:  # BUY sinyali
                            # BUY sinyali için buy_boost uygula
                            old_conf = confidence
                            confidence = min(0.99, confidence + adjustment['buy_boost'])
                            if adjustment['buy_boost'] != 0:
                                logger.info(f"📊 MARKET INTEL BUY: {symbol} | Funding: {intel.funding_rate*100:+.3f}% | " +
                                          f"L/S: {intel.long_short_ratio:.2f} | F&G: {intel.fear_greed_index} | " +
                                          f"Conf: {old_conf:.2f}→{confidence:.2f}")
                        
                        elif prediction == 2:  # SELL sinyali
                            # SELL sinyali için sell_boost uygula
                            old_conf = confidence
                            confidence = min(0.99, confidence + adjustment['sell_boost'])
                            if adjustment['sell_boost'] != 0:
                                logger.info(f"📊 MARKET INTEL SELL: {symbol} | Funding: {intel.funding_rate*100:+.3f}% | " +
                                          f"L/S: {intel.long_short_ratio:.2f} | F&G: {intel.fear_greed_index} | " +
                                          f"Conf: {old_conf:.2f}→{confidence:.2f}")
                        
                        # Uyarıları logla
                        for warn in adjustment['warnings']:
                            logger.info(f"   └─ {warn}")
                            
                except Exception as e:
                    logger.debug(f"Market intel processing: {e}")
            
            # === TABULA RASA: TEKNİK ANALİZ OVERRIDE ===
            # Eğer AI "Neutral" (0) diyorsa ama teknik indikatörler bağırıyorsa, AI'yı dinleme!
            if prediction == 0:
                rsi = features_row.get('rsi_14', 50)
                stoch_k = features_row.get('stoch_k', 50)
                
                # Güçlü AL sinyali (RSI < 30 ve Stoch < 20)
                # FIX: RSI 0.0 ise veri hatasıdır, dikkate alma (rsi > 1 check)
                if 1 < rsi < 30 and stoch_k < 20: 
                    prediction = 1 # BUY
                    confidence = 0.65 # Başlangıç güveni
                    logger.info(f"🧬 TABULA RASA: AI Neutral ama Teknik AL veriyor (RSI: {rsi:.1f}) -> BUY")
                
                # Güçlü SAT sinyali (RSI > 70 ve Stoch > 80)
                elif rsi > 70 and stoch_k > 80:
                    prediction = 2 # SELL
                    confidence = 0.65 # Başlangıç güveni
                    logger.info(f"🧬 TABULA RASA: AI Neutral ama Teknik SAT veriyor (RSI: {rsi:.1f}) -> SELL")
            
            return int(prediction), float(confidence)
            
        except Exception as e:
            logger.error(f"AI tahmin hatası: {e}")
            return None, 0.0

    async def _perform_memory_cleanup(self):
        """Gelişmiş bellek temizleme - 8GB RAM İÇİN OPTİMİZE"""
        try:
            current_time = asyncio.get_event_loop().time()
            
            # RAM kullanımını kontrol et
            memory_usage = self._get_memory_usage()
            if memory_usage > self.ram_critical_threshold:
                logger.warning(f"🚨 KRİTİK RAM KULLANIMI: %{memory_usage:.1f} - ACİL TEMİZLİK (8GB Sistem)")
                self._emergency_memory_cleanup()
            elif memory_usage > self.ram_warning_threshold:
                logger.warning(f"⚠️ YÜKSEK RAM KULLANIMI: %{memory_usage:.1f} - Agresif temizlik (8GB Sistem)")
                # Uyarı seviyesinde de agresif temizlik
                await self._aggressive_memory_cleanup()
            
            # Düzenli temizlik
            if current_time - self.last_memory_cleanup < self.memory_cleanup_interval:
                return
                
            # Processed mumları temizle
            if len(self.processed_mums) > self.max_processed_mums:
                # Sadece son %50'sini tut
                self.processed_mums = set(list(self.processed_mums)[-self.max_processed_mums//2:])
            
            # Signal lock'u temizle
            if len(self.signal_lock) > 500:  # 1000 → 500 (8GB için)
                lock_list = sorted(self.signal_lock, key=lambda x: x[1])
                self.signal_lock = set(lock_list[-250:])  # 500 → 250
            
            # Cache temizleme
            if current_time - self.last_cache_cleanup >= self.cache_cleanup_interval:
                self.kline_data_cache.cleanup()
                
                # Multi-timeframe cache temizleme
                await self._cleanup_mtf_cache()
                
                self.last_cache_cleanup = current_time
                
                # Feature cache'i temizle
                if len(self.feature_cache) > 100:  # 50 → 100 (Daha fazla fırsat için)
                    keys_to_remove = list(self.feature_cache.keys())[:-50]  # 25 → 50
                    for key in keys_to_remove:
                        del self.feature_cache[key]
            
            # Garbage collection (daha sık)
            gc.collect()
            
            self.last_memory_cleanup = current_time
            
            logger.debug(f"🧹 Bellek temizleme tamamlandı. RAM: %{memory_usage:.1f}")
            
        except Exception as e:
            logger.error(f"Bellek temizleme hatası: {e}")
    
    async def _aggressive_memory_cleanup(self):
        """Agresif bellek temizleme (8GB RAM için)"""
        try:
            # Cache'leri küçült
            if len(self.kline_data_cache._cache) > 30:
                # En az kullanılanları sil
                items_to_remove = sorted(
                    self.kline_data_cache._access_count.items(), 
                    key=lambda x: x[1]
                )[:10]
                for symbol, _ in items_to_remove:
                    if symbol in self.kline_data_cache._cache:
                        del self.kline_data_cache._cache[symbol]
                        del self.kline_data_cache._access_count[symbol]
            
            # Multi-timeframe cache temizle
            await self._cleanup_mtf_cache()
            
            # Feature cache'i temizle
            if len(self.feature_cache) > 30:
                keys_to_remove = list(self.feature_cache.keys())[:-15]
                for key in keys_to_remove:
                    del self.feature_cache[key]
            
            gc.collect()
            
        except Exception as e:
            logger.debug(f"Agresif temizlik hatası: {e}")
    
    async def _cleanup_mtf_cache(self):
        """Multi-timeframe cache temizleme"""
        try:
            # 15m cache
            if len(self.kline_cache_15m) > self.max_mtf_cache_size:
                keys_to_remove = list(self.kline_cache_15m.keys())[:-self.max_mtf_cache_size]
                for key in keys_to_remove:
                    del self.kline_cache_15m[key]
            
            # 1h cache
            if len(self.kline_cache_1h) > self.max_mtf_cache_size:
                keys_to_remove = list(self.kline_cache_1h.keys())[:-self.max_mtf_cache_size]
                for key in keys_to_remove:
                    del self.kline_cache_1h[key]
            
            # 4h cache (sadece major coinler, daha küçük)
            if len(self.kline_cache_4h) > 10:  # 4h için daha küçük limit
                keys_to_remove = list(self.kline_cache_4h.keys())[:-10]
                for key in keys_to_remove:
                    del self.kline_cache_4h[key]
        
        except Exception as e:
            logger.debug(f"MTF cache temizleme hatası: {e}")

    def _emergency_memory_cleanup(self):
        """Acil bellek temizleme - 8GB RAM İÇİN OPTİMİZE"""
        try:
            logger.critical("🚨 ACİL BELLEK TEMİZLEME BAŞLATILDI (8GB RAM)")
            
            # Tüm cache'leri temizle - Daha agresif
            self.kline_data_cache = OptimizedDataCache(max_size=20)  # 30 → 20
            self.feature_cache.clear()
            self.depth_cache.clear()
            
            # Multi-timeframe cache'leri temizle
            self.kline_cache_15m.clear()
            self.kline_cache_1h.clear()
            # 4h cache'i sadece major coinler için tut
            major_only_4h = {k: v for k, v in self.kline_cache_4h.items() if k in self.major_symbols}
            self.kline_cache_4h = major_only_4h
            
            # Processed mumları temizle
            self.processed_mums.clear()
            
            # Signal lock'u temizle
            self.signal_lock.clear()
            
            # Signal history'yi sınırla
            if len(self.signal_history) > 50:  # 100 → 50 (8GB için)
                self.signal_history = self.signal_history[-50:]
            
            # Momentum cluster'ı temizle
            self.recent_momentum.clear()
            
            # Garbage collection (2 kez)
            gc.collect()
            gc.collect()
            
            logger.critical("✅ ACİL BELLEK TEMİZLEME TAMAMLANDI (8GB RAM)")
            
        except Exception as e:
            logger.error(f"Acil bellek temizleme hatası: {e}")

    async def _handle_klines_advanced(self):
        """Gelişmiş kline işleyici - RAM optimize ve VERİ TİPİ UYUMLU"""
        logger.info("🎯 RAM OPTİMİZE MOTOR AKTİF")
        
        processed_count = 0
        last_log_time = 0
        
        # İstatistikler için counter'lar
        scan_stats = {
            'total': 0,
            'no_cache': 0,
            'no_feature': 0,
            'no_prediction': 0,
            'low_confidence': 0,
            'vetoed': 0,
            'signals': 0
        }
        scanned_symbols = set()  # Taranan sembolleri tut
        
        # LOG: Handler başlatıldı
        logger.info("🕐 KLİNE HANDLER BAŞLATILDI - Mum verilerini bekliyorum...")
        
        last_heartbeat = asyncio.get_event_loop().time()
        last_stats_report = asyncio.get_event_loop().time()
        
        while self._running:
            try:
                processed_count += 1  # Her döngüde artır (continue'lardan etkilenmesin)
                
                # Her 50 işlemde bir bellek temizleme ve İSTATİSTİK RAPORU (DEBUG)
                if processed_count % 50 == 0:
                    await self._perform_memory_cleanup()
                    
                    # İstatistik Raporu (Her 50 işlemde veya 1 dakikada bir)
                    current_time = asyncio.get_event_loop().time()
                    if current_time - last_stats_report > 60 or processed_count % 100 == 0:
                        if scan_stats['total'] > 0:
                            logger.info(f"📊 TARAMA ÖZETİ ({scan_stats['total']} işlem):")
                            logger.info(f"   ├─ Tarananlar ({len(scanned_symbols)}): {', '.join(list(scanned_symbols)[:10])}...")
                            logger.info(f"   ├─ Cache Yok: {scan_stats['no_cache']}")
                            logger.info(f"   ├─ Feature Yok: {scan_stats['no_feature']}")
                            logger.info(f"   ├─ AI Pasif/Neutral: {scan_stats['no_prediction']}")
                            logger.info(f"   ├─ Düşük Güven: {scan_stats['low_confidence']}")
                            logger.info(f"   ├─ Filtre Veto: {scan_stats['vetoed']}")
                            logger.info(f"   └─ SİNYAL: {scan_stats['signals']}")
                            # Sıfırla
                            for k in scan_stats: scan_stats[k] = 0
                            scanned_symbols.clear()
                        last_stats_report = current_time
                
                # Heartbeat (Her 60 saniyede bir)
                current_time = asyncio.get_event_loop().time()
                if current_time - last_heartbeat > 60:
                    logger.info(f"💓 SİSTEM AKTİF: Mum kapanışları bekleniyor... (İşlenen: {processed_count})")
                    last_heartbeat = current_time
                
                try:
                    kline_data = await asyncio.wait_for(self.kline_queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    processed_count -= 1 # Timeout ise sayma
                    continue
                
                symbol = kline_data.get('s')
                kline = kline_data.get('k')
                
                if symbol:
                    scanned_symbols.add(symbol)
                
                if not symbol or not kline or not kline.get('x', False):
                    continue
                    
                mum_key = (symbol, kline['t'])
                if mum_key in self.processed_mums:
                    continue
                self.processed_mums.add(mum_key)
                
                if symbol not in self.kline_data_cache:
                    # Cache'de yoksa devam et (aşağıda eklenecek)
                    # logger.debug(f"⏭️ {symbol} cache'de yok, başlatılıyor...")
                    scan_stats['no_cache'] += 1
                    
                # Veriyi güncelle - VERİ TİPİ UYUMLU HALE GETİRİLDİ
                df = self.kline_data_cache.get(symbol, pd.DataFrame())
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
                
                # DataFrame boyutunu sınırla - 8GB RAM İÇİN
                df = df.iloc[-100:]  # 150 → 100 (daha az RAM)
                
                # Data type'ları tekrar kontrol et ve uyumlu hale getir
                df = df.astype({
                    'open': 'float32',
                    'high': 'float32',
                    'low': 'float32',
                    'close': 'float32',
                    'volume': 'float32'
                })
                
                self.kline_data_cache[symbol] = df
                
                # Major coin verilerini özel olarak güncelle
                if symbol == "BTCUSDT":
                    self.btc_5m_data = df
                elif symbol == "ETHUSDT":
                    self.eth_5m_data = df
                elif symbol == "BNBUSDT":
                    self.bnb_5m_data = df
                
                # Multi-timeframe analizi
                mtf_analysis = self._analyze_multi_timeframe_signals(symbol)
                
                # MİNİMUM VERİ KONTROLÜ: Feature hesaplamak için en az 25 mum gerekli
                if len(df) < 25:
                    # Cache boşsa veya yetersizse, REST API ile doldurmayı dene (On-Demand)
                    if len(df) < 20: 
                        try:
                           # logger.debug(f"ℹ️ {symbol} için geçmiş veri indiriliyor (On-Demand)...")
                           await self._prefill_historical_data(symbol)
                           # Veriyi yeniden çek
                           df = self.kline_data_cache.get(symbol, pd.DataFrame())
                        except Exception:
                           pass
                    
                    if len(df) < 25:
                        # logger.debug(f"⏭️ {symbol} yeterli veri yok ({len(df)}/25), cache dolduruluyor...")
                        scan_stats['no_feature'] += 1  # Feature yok olarak say (ama continue etme - cache dolsun)
                        scan_stats['total'] += 1
                        continue  # Yeterli veri birikince analiz yapılacak
                
                # Özellik hesaplama
                features = self._calculate_advanced_features(symbol, df)
                if features is None:
                    logger.debug(f"⏭️ {symbol} feature hesaplanamadı, atlanıyor")
                    scan_stats['no_feature'] += 1
                    scan_stats['total'] += 1
                    continue
                
                self.feature_cache[symbol] = features
                
                # AI tahmini - ASYNC THREAD (Main loop bloklanmaz)
                prediction, confidence = await asyncio.to_thread(self._predict_ai, features, symbol=symbol)
                if prediction is None or prediction == 0:
                    logger.debug(f"⏭️ {symbol} AI tahmini yok/neutral, atlanıyor")
                    scan_stats['no_prediction'] += 1
                    scan_stats['total'] += 1
                    continue
                
                # Multi-timeframe consensus kontrolü
                if mtf_analysis['consensus'] != 0:
                    # Consensus varsa confidence'i artır
                    if (prediction == 1 and mtf_analysis['consensus'] == 1) or \
                       (prediction == 2 and mtf_analysis['consensus'] == -1):
                        confidence = min(0.99, confidence + mtf_analysis['strength'] * 0.15)  # %15'e kadar bonus
                        logger.debug(f"🔥 {symbol} | MTF Consensus: {mtf_analysis['consensus']} | Güç: {mtf_analysis['strength']:.2f} | Confidence boost!")
                    elif (prediction == 1 and mtf_analysis['consensus'] == -1) or \
                         (prediction == 2 and mtf_analysis['consensus'] == 1):
                        # Consensus ters yönde - Confidence'i düşür
                        confidence = confidence * 0.7  # %30 azalt
                        logger.debug(f"⚠️ {symbol} | MTF Consensus ters yönde - Confidence düşürüldü")
                
                # Kalite skoru hesapla
                quality_score = self._calculate_quality_score(features)
                
                # === NEXUS AI CONFIDENCE BOOST ===
                # Groq AI'dan sinyal onayı al (sinyal reddetmez, sadece confidence ayarlar)
                signal_type_text = "BUY" if prediction == 1 else "SELL" if prediction == 2 else "NEUTRAL"
                ai_boost_applied = False
                
                if self.nexus_ai and self.config.get('ai_settings', {}).get('use_for_signals', True):
                    try:
                        # ASENKRON-UMLU SENKRON ÇAĞRI (asyncio.to_thread ile)
                        # Bu sayede main loop bloklanmaz, arka planda thread içinde çalışır.
                        ai_result = await asyncio.to_thread(
                            self.nexus_ai.analyze_signal_sync, 
                            features, symbol, signal_type_text, confidence
                        )
                        
                        # Confidence adjustment uygula
                        old_confidence = confidence
                        confidence += ai_result.get('confidence_adjustment', 0)
                        confidence = max(0.1, min(0.99, confidence))  # Sınırla
                        
                        ai_boost_applied = True
                        ai_recommendation = ai_result.get('recommendation', 'HOLD')
                        ai_risk = ai_result.get('risk_level', 'MEDIUM')
                        
                        if ai_result.get('confidence_adjustment', 0) != 0:
                            logger.info(f"🧠 NEXUS AI: {symbol} | {ai_recommendation} | Confidence: %{old_confidence*100:.1f} → %{confidence*100:.1f} | Risk: {ai_risk}")
                        
                    except Exception as e:
                        logger.debug(f"NEXUS AI analiz hatası {symbol}: {e}")
                
                # LOG: AI Tahmin Detayı (her token için - kullanıcı sistemi hissetsin)
                ai_badge = "🧠" if ai_boost_applied else "🔍"
                logger.info(f"{ai_badge} AI TARAMA: {symbol} → {signal_type_text} | Güven: %{confidence*100:.1f} | Kalite: {quality_score:.0f} | MTF: {mtf_analysis['consensus']}")
                
                if confidence < self.MIN_CONFIDENCE_LOW:
                    logger.info(f"❌ {symbol} RED: Güven çok düşük (%{confidence*100:.1f} < %{self.MIN_CONFIDENCE_LOW*100:.1f})")
                    scan_stats['low_confidence'] += 1
                    scan_stats['total'] += 1
                    continue
                
                signal_type = "BUY" if prediction == 1 else "SELL"
                
                # Momentum clustering kontrolü
                #if not self._check_momentum_cluster(symbol, signal_type):
                 #   logger.debug(f"🚫 {symbol} | Momentum cluster yetersiz - Sinyal veto edildi")
                  #  continue
                
                # Multi-timeframe bonus ekle
                if mtf_analysis['strength'] > 0.5:
                    quality_score = min(100, quality_score + 15)  # MTF consensus bonusu
                
                # Gelişmiş filtreleme - DETAYLI LOG
                filter_passed, filter_reason = self._apply_advanced_filters(symbol, features, prediction)
                
                # === KALITE KONTROLÜ: ÖĞRENME FİLTRESİ ===
                # Beynin öğrendiklerini ZORUNLU olarak uygula
                should_skip, skip_reason = self._should_skip_signal_by_learning(confidence, quality_score)
                if should_skip:
                    logger.info(f"🧠 {symbol} ÖĞRENME FİLTRESİ REDDETTİ: {skip_reason}")
                    scan_stats['vetoed'] += 1
                    scan_stats['total'] += 1
                    continue
                
                if not filter_passed:
                    # TEK KURAL: Filtreler reddettiyse REDDET. İstisna YOK.
                    logger.warning(f"🚫 {symbol} VETO: {filter_reason}")
                    logger.info(f"   └─ Güven: %{confidence*100:.1f} | Kalite: {quality_score:.0f} | {signal_type_text} sinyali engellendi")
                    scan_stats['vetoed'] += 1
                    scan_stats['total'] += 1
                    continue
                else:
                    # Filtreleri geçti!
                    logger.info(f"✅ {symbol} FİLTRELERİ GEÇTİ | Öncelik belirleniyor...")
                
                # Öncelik belirleme
                priority = self._evaluate_signal_priority(features, confidence, quality_score)
                
                # Dinamik pozisyon büyüklüğü hesapla
                current_hour = datetime.datetime.now().hour
                hour_perf = self.hourly_performance[current_hour]
                position_size = self._calculate_dynamic_position_size(confidence, quality_score, hour_perf)
                
                # Önceliğe göre güven kontrolü - HEM BUY HEM SELL İÇİN ZORUNLU
                min_confidence_map = {
                    SignalPriority.HIGH: self.adaptive_confidence.get('HIGH', self.MIN_CONFIDENCE_HIGH),
                    SignalPriority.MEDIUM: self.adaptive_confidence.get('MEDIUM', self.MIN_CONFIDENCE_MEDIUM), 
                    SignalPriority.LOW: self.adaptive_confidence.get('LOW', self.MIN_CONFIDENCE_LOW)
                }
                
                # BUY ve SELL aynı kurallara tabi - İSTİSNA YOK
                if confidence < min_confidence_map[priority]:
                    logger.info(f"❌ {symbol} | {signal_type} Düşük Güven Reddi ({priority.name} Eşiği): {confidence:.3f} < {min_confidence_map[priority]:.3f}")
                    continue
                
                # Sinyal kilidi
                lock_key = (symbol, new_time)
                if lock_key in self.signal_lock:
                    continue
                self.signal_lock.add(lock_key)
                
                # Momentum cluster'a ekle
                self.recent_momentum.append({
                    'symbol': symbol,
                    'direction': signal_type,
                    'timestamp': datetime.datetime.now()
                })
                # Eski momentum verilerini temizle
                current_time = datetime.datetime.now()
                self.recent_momentum = [
                    m for m in self.recent_momentum 
                    if (current_time - m['timestamp']).total_seconds() < self.momentum_cluster_window
                ]
                
                # Sinyal gönder (position_size ile)
                signal_sent = await self._send_advanced_signal(
                    symbol=symbol,
                    signal_type=signal_type,
                    entry_price=float(kline['c']),
                    confidence=confidence,
                    priority=priority,
                    features=features,
                    quality_score=quality_score,
                    position_size=position_size,
                    mtf_consensus=mtf_analysis['consensus'],
                    mtf_strength=mtf_analysis['strength'],
                    is_sniper=False,
                    is_shadow=False
                )
                
                # Sadece sinyal gerçekten gönderildiyse logla ve say
                if not signal_sent:
                    scan_stats['vetoed'] += 1
                    scan_stats['total'] += 1
                    continue
                
                scan_stats['signals'] += 1
                scan_stats['total'] += 1
                
                # Performans takibi için sinyal kaydet
                current_hour = datetime.datetime.now().hour
                self.hourly_performance[current_hour]['total_signals'] += 1
                current_day = datetime.datetime.now().weekday()
                self.daily_performance[current_day]['total_signals'] += 1
                
                # LOG: SİNYAL ÜRETİLDİ - DETAYLI
                logger.info(f"🎯 ═══════════════════════════════════════════")
                logger.info(f"🚀 {symbol} SİNYAL ÜRETİLDİ!")
                logger.info(f"   ├─ Yön: {signal_type} ({priority.value} öncelik)")
                logger.info(f"   ├─ Giriş: ${float(kline['c']):.4f}")
                logger.info(f"   ├─ Güven: %{confidence*100:.1f} | Kalite: {quality_score:.0f}")
                logger.info(f"   ├─ Pozisyon: {position_size:.2f}x")
                logger.info(f"   ├─ MTF Consensus: {mtf_analysis['consensus']} (Güç: {mtf_analysis['strength']:.2f})")
                logger.info(f"   └─ Saat Dilimi: {current_hour}:00 (WR: {self.hourly_performance[current_hour].get('win_rate', 0):.1f}%)")
                logger.info(f"🎯 ═══════════════════════════════════════════")
                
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
        """
        Canlı volatilite tarayıcı - REST API ODAKLI (Tam Kapsam)
        WebSocket yerine REST API kullanarak tüm piyasayı eksiksiz tarar.
        """
        logger.info("📈 Optimize volatilite tarayıcı başlatıldı (REST API Modu)...")
        
        while self._running:
            try:
                # Her 5 dakikada bir tam tarama yap
                start_time = asyncio.get_event_loop().time()
                
                # REST API'den tüm tickerları çek
                url = f"https://{self.BINANCE_REST_URL}/fapi/v1/ticker/24hr"
                async with self.http_session.get(url, timeout=10) as resp:
                    if resp.status == 200:
                        tickers = await resp.json()
                        
                        # LOG: Tarama başlangıcı
                        logger.info(f"🔎 TAM PİYASA TARAMASI: {len(tickers)} sembol analiz ediliyor...")
                        
                        filtered_symbols = []
                        for ticker in tickers:
                            try:
                                symbol = ticker.get('symbol')
                                if not symbol or not symbol.endswith('USDT'):
                                    continue
                                    
                                if any(x in symbol for x in ['BUSD', 'UP', 'DOWN', 'BULL', 'BEAR', 'USDC']):
                                    continue
                                
                                volume = float(ticker.get('quoteVolume', 0))
                                change_pct = abs(float(ticker.get('priceChangePercent', 0)))
                                
                                # FIRSAT EŞİTLİĞİ FORMÜLÜ
                                if volume > 500000 and change_pct > 0.8:
                                    score = np.log10(volume) * (change_pct ** 1.5)
                                    filtered_symbols.append({'symbol': symbol, 'score': score})
                                    
                            except (ValueError, TypeError):
                                continue
                        
                        # En iyileri seç
                        filtered_symbols.sort(key=lambda x: x['score'], reverse=True)
                        new_top_symbols = [s['symbol'] for s in filtered_symbols[:self.top_n_symbols]]
                        
                        # Listeyi güncelle
                        await self._update_volatility_list(new_top_symbols)
                        
                        # LOG: Sonuç
                        logger.info(f"✅ TARAMA TAMAMLANDI: {len(filtered_symbols)} uygun aday -> Top {len(new_top_symbols)} seçildi")
                        try:
                            top_5 = ', '.join(new_top_symbols[:5])
                            logger.info(f"📊 LİDERLER: {top_5}")
                        except:
                            pass
                            
                    else:
                        logger.warning(f"REST API hatası: {resp.status}")
                
                # Bir sonraki taramaya kadar bekle (5 dakika)
                # Ancak döngüyü bloklamamak için kısa uykularla bekle
                elapsed = asyncio.get_event_loop().time() - start_time
                sleep_time = max(10, self.volatility_update_interval - elapsed)
                
                # Uyku döngüsü (her 1 saniyede bir running kontrolü)
                for _ in range(int(sleep_time)):
                    if not self._running: break
                    await asyncio.sleep(1)
                    
            except Exception as e:
                logger.error(f"Volatilite tarama hatası: {e}")
                await asyncio.sleep(10)
    async def _update_volatility_list(self, new_top_symbols: List[str]):
        """Volatilite listesini güncelle ve gerekli aksiyonları al"""
        try:
            current_set = set(self.top_volatility_symbols)
            new_set = set(new_top_symbols)
            
            if current_set != new_set:
                newly_added = list(new_set - current_set)
                removed = list(current_set - new_set)
                
                logger.info(f"🔄 VOLATİLİTE LİSTESİ GÜNCELLENDİ: +{len(newly_added)} yeni, -{len(removed)} düştü")
                
                if newly_added:
                    # Yeni semboller için veri yükle (HEPSİ İÇİN - ARKA PLANDA)
                    # Limit kaldırıldı: Kullanıcı hızlı başlangıç istiyor.
                    logger.info(f"📥 {len(newly_added)} yeni sembol için veri yükleniyor (Arka Plan)...")
                    tasks = []
                    for symbol in newly_added:
                        task = asyncio.create_task(self._prefill_historical_data(symbol))
                        tasks.append(task)
                    
                    # Arka planda bekle, ana döngüyü bloklama
                    asyncio.create_task(self._wait_for_tasks(tasks))
                
                # Abonelikleri güncelle (Binance Stream Limiti: 200 stream, 70 sembol x 2 = 140)
                await self.data_handler.update_subscriptions(new_top_symbols[:70])
                
                self.top_volatility_symbols = new_top_symbols
                self._send_to_gui("volatile", new_top_symbols)
                
        except Exception as e:
            logger.error(f"Liste güncelleme hatası: {e}")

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
                
                # Adaptif optimizasyon analizi
                await self._analyze_and_optimize_performance()
                
                await asyncio.sleep(self.sentiment_update_interval)
                analysis_count += 1
            except Exception as e:
                logger.error(f"Piyasa analiz hatası: {e}")
                await asyncio.sleep(60)
    
    async def _update_signal_performance(self, signal_id: int, status: str, pnl: float):
        """Sinyal performansını güncelle (adaptif öğrenme için)"""
        try:
            # Sinyal geçmişinden bul
            signal = None
            for s in self.signal_history:
                if hasattr(s, 'id') and s.id == signal_id:
                    signal = s
                    break
            
            if not signal:
                return
            
            # Zaman bilgilerini al
            signal_time = signal.timestamp
            hour = signal_time.hour
            day = signal_time.weekday()
            
            # Performans güncelle
            is_win = 'SUCCESS' in status
            is_loss = 'FAILED' in status
            
            if is_win or is_loss:
                # Saatlik performans
                perf = self.hourly_performance[hour]
                perf['total_signals'] += 1
                if is_win:
                    perf['wins'] += 1
                    perf['total_pnl'] += pnl
                else:
                    perf['losses'] += 1
                    perf['total_pnl'] += pnl
                
                if perf['total_signals'] > 0:
                    perf['win_rate'] = (perf['wins'] / perf['total_signals']) * 100
                    perf['avg_pnl'] = perf['total_pnl'] / perf['total_signals']
                perf['last_update'] = datetime.datetime.now()
                
                # Günlük performans
                day_perf = self.daily_performance[day]
                day_perf['total_signals'] += 1
                if is_win:
                    day_perf['wins'] += 1
                    day_perf['total_pnl'] += pnl
                else:
                    day_perf['losses'] += 1
                    day_perf['total_pnl'] += pnl
                
                if day_perf['total_signals'] > 0:
                    day_perf['win_rate'] = (day_perf['wins'] / day_perf['total_signals']) * 100
                    day_perf['avg_pnl'] = day_perf['total_pnl'] / day_perf['total_signals']
                
                logger.debug(f"📊 Performans güncellendi: Saat {hour}:00 - WR: {perf['win_rate']:.1f}%, PnL: {perf['avg_pnl']:.2f}%")
        
        except Exception as e:
            logger.error(f"Performans güncelleme hatası: {e}")
    
    async def _analyze_and_optimize_performance(self):
        """Performans analizi yap ve filtreleri dinamik olarak optimize et"""
        try:
            if not self.SMART_LEARNING_ENABLED:
                # Eğer özellik kapalıysa, varsayılan değerlere dön ve çık
                if self.adaptive_filters['confidence_multiplier'] != 1.0:
                    self.adaptive_filters = {k: 1.0 for k in self.adaptive_filters}
                    logger.info("🤖 Akıllı öğrenme kapatıldı. Filtreler varsayılan değerlere döndürüldü.")
                return

            current_time = asyncio.get_event_loop().time()
            if current_time - self.last_performance_analysis < self.performance_analysis_interval:
                return
            
            # Config dosyasını dinamik olarak yeniden yükle (GUI değişikliklerini yakalamak için)
            try:
                new_config = self.load_config()
                if new_config:
                    self.config = new_config
                    self.apply_config_filters()
                    logger.debug("🔄 Config dosyası ve filtreler güncellendi.")
            except Exception as e:
                logger.error(f"Config reload hatası: {e}")
            
            current_hour = datetime.datetime.now().hour
            current_day = datetime.datetime.now().weekday()
            
            # Mevcut saat dilimi performansı
            hour_perf = self.hourly_performance[current_hour]
            
            # Adaptif optimizasyon (yeterli veri varsa)
            if hour_perf['total_signals'] >= self.min_signals_for_adaptation:
                win_rate = hour_perf['win_rate']
                avg_pnl = hour_perf['avg_pnl']
                
                # Performansa göre filtreleri ayarla
                if win_rate > 70 and avg_pnl > 1.0:
                    # Çok iyi performans - Filtreleri gevşet, daha fazla sinyal
                    self.adaptive_filters['confidence_multiplier'] = 0.90  # %10 gevşetme
                    self.adaptive_filters['stoch_rsi_k_multiplier'] = 0.95
                    self.adaptive_filters['price_change_multiplier'] = 0.95
                    self.adaptive_filters['volatility_multiplier'] = 1.05  # Biraz daha volatilite kabul et
                    logger.info(f"🎯 Saat {current_hour}:00 - MÜKEMMEL PERFORMANS (WR: {win_rate:.1f}%, PnL: {avg_pnl:.2f}%) - Filtreler gevşetildi")
                
                elif win_rate > 60 and avg_pnl > 0.5:
                    # İyi performans - Hafif gevşetme
                    self.adaptive_filters['confidence_multiplier'] = 0.95
                    self.adaptive_filters['stoch_rsi_k_multiplier'] = 0.98
                    self.adaptive_filters['price_change_multiplier'] = 0.98
                    logger.debug(f"✅ Saat {current_hour}:00 - İYİ PERFORMANS (WR: {win_rate:.1f}%, PnL: {avg_pnl:.2f}%) - Hafif gevşetme")
                
                elif win_rate < 40 or avg_pnl < -0.5:
                    # Kötü performans - Filtreleri sıkılaştır
                    self.adaptive_filters['confidence_multiplier'] = 1.05  # %5 hafif sıkılaştırma (Eski: %15 çok sertti)
                    self.adaptive_filters['stoch_rsi_k_multiplier'] = 1.10
                    self.adaptive_filters['price_change_multiplier'] = 1.10
                    self.adaptive_filters['volatility_multiplier'] = 0.90  # Daha az volatilite kabul et
                    logger.warning(f"⚠️ Saat {current_hour}:00 - DÜŞÜK PERFORMANS (WR: {win_rate:.1f}%, PnL: {avg_pnl:.2f}%) - Filtreler sıkılaştırıldı")
                
                else:
                    # Orta performans - Mevcut ayarları koru
                    self.adaptive_filters['confidence_multiplier'] = 1.0
                    self.adaptive_filters['stoch_rsi_k_multiplier'] = 1.0
                    self.adaptive_filters['price_change_multiplier'] = 1.0
                    self.adaptive_filters['volatility_multiplier'] = 1.0
                
                # Confidence threshold'ları güncelle
                self.adaptive_confidence['HIGH'] = self.MIN_CONFIDENCE_HIGH * self.adaptive_filters['confidence_multiplier']
                self.adaptive_confidence['MEDIUM'] = self.MIN_CONFIDENCE_MEDIUM * self.adaptive_filters['confidence_multiplier']
                self.adaptive_confidence['LOW'] = self.MIN_CONFIDENCE_LOW * self.adaptive_filters['confidence_multiplier']
            
            # Günlük performans analizi
            day_perf = self.daily_performance[current_day]
            if day_perf['total_signals'] >= self.min_signals_for_adaptation:
                day_win_rate = day_perf['win_rate']
                day_avg_pnl = day_perf['avg_pnl']
                
                if day_win_rate > 65 and day_avg_pnl > 0.8:
                    # Gün bazlı bonus - Quality score'a ek puan
                    self.adaptive_filters['quality_score_multiplier'] = 1.1
                    logger.info(f"📅 Gün {current_day} - İYİ GÜNLÜK PERFORMANS (WR: {day_win_rate:.1f}%, PnL: {day_avg_pnl:.2f}%)")
                elif day_win_rate < 45 or day_avg_pnl < -0.3:
                    # Gün bazlı ceza - Quality score'a eksi puan
                    self.adaptive_filters['quality_score_multiplier'] = 0.9
                    logger.warning(f"📅 Gün {current_day} - DÜŞÜK GÜNLÜK PERFORMANS (WR: {day_win_rate:.1f}%, PnL: {day_avg_pnl:.2f}%)")
                else:
                    self.adaptive_filters['quality_score_multiplier'] = 1.0
            
            self.last_performance_analysis = current_time
        
        except Exception as e:
            logger.error(f"Performans analiz hatası: {e}")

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
