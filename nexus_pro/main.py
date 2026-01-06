# ============================================================
# NEXUS PRO - Main Entry Point
# ============================================================
# Modüler, AI-destekli crypto trading botu
# Hedef: 100 sinyal/gün, %80+ win rate
# ============================================================

import asyncio
import logging
import signal
import sys
from typing import Optional
from datetime import datetime

# Nexus Pro modülleri
from config import settings, load_settings_from_env
from core import DataProvider
from ai import (
    SignalGenerator, 
    TechnicalAnalyzer,
    ConfidenceScorer,
    MarketRegimeDetector,
    SignalType
)
# Try optimized HMM
try:
    from ai.hmm_regime import HammMarketRegime
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
from risk import RiskManager
from api import app, broadcast_signal, broadcast_stats, broadcast_log
import uvicorn

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("nexus_pro")

class NexusPro:
    """
    NEXUS PRO Trading Bot
    
    Ana bileşenler:
    - DataProvider: Gerçek zamanlı veri
    - SignalGenerator: Teknik analiz + sinyal üretimi
    - ConfidenceScorer: Multi-indicator güven puanlama
    - MarketRegimeDetector: Bull/Bear/Sideways tespiti
    - RiskManager: Pozisyon + risk yönetimi
    """
    
    def __init__(self):
        load_settings_from_env()
        
        # Bileşenler
        self.data_provider = DataProvider()
        self.signal_generator = SignalGenerator(settings.trading)
        self.confidence_scorer = ConfidenceScorer()
        self.regime_detector = MarketRegimeDetector()
        
        # HMM Initialization
        self.hmm_detector = HammMarketRegime() if HMM_AVAILABLE else None
        if HMM_AVAILABLE:
            logger.info("🧠 HMM AI Engine Active")
        else:
            logger.warning("⚠️ HMM not available (install hmmlearn). Using Rule-based.")
            
        self.risk_manager = RiskManager(settings.risk)
        
        # State
        self._running = False
        self.signals_today = 0
        self.symbols: list = []
        
        # Inject self into API
        import api.server
        api.server.bot_instance = self
        
        logger.info("🚀 NEXUS PRO initialized")
        
    async def start(self):
        """Botu başlat"""
        logger.info("=" * 50)
        logger.info("🚀 NEXUS PRO - Starting...")
        logger.info("=" * 50)
        
        self._running = True
        
        # En volatil sembolleri al
        async with self.data_provider._session or await self._init_session():
            self.symbols = await self.data_provider.get_top_volatile_symbols(
                limit=settings.trading.max_symbols
            )
            
        if not self.symbols:
            self.symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]  # Fallback
            
        logger.info(f"📊 {len(self.symbols)} sembol izlenecek")
        logger.info(f"🎯 Hedef: {settings.trading.max_signals_per_day} sinyal/gün")
        logger.info(f"📈 Min Confidence: {settings.trading.min_confidence * 100:.0f}%")
        
        # WebSocket'e abone ol
        self.data_provider.subscribe(self.on_candle_close)
        
        # Ana döngü
        try:
            await self.data_provider.start(
                symbols=self.symbols,
                timeframes=[settings.trading.primary_timeframe]
            )
        except asyncio.CancelledError:
            logger.info("Shutdown signal received")
        finally:
            await self.stop()
            
    async def _init_session(self):
        """Session başlat"""
        import aiohttp
        self.data_provider._session = aiohttp.ClientSession()
        return self.data_provider._session
            
    async def stop(self):
        """Botu durdur"""
        logger.info("🛑 NEXUS PRO durduruluyor...")
        self._running = False
        await self.data_provider.stop()
        
        # Günlük özet
        stats = self.risk_manager.get_daily_stats()
        logger.info("=" * 50)
        logger.info("📊 GÜNLÜK ÖZET:")
        logger.info(f"   Toplam Sinyal: {self.signals_today}")
        logger.info(f"   İşlem: {stats['trades']} (W:{stats['wins']} L:{stats['losses']})")
        logger.info(f"   Win Rate: {stats['win_rate']*100:.1f}%")
        logger.info(f"   PnL: {stats['pnl']:.2f}")
        logger.info("=" * 50)
        
    async def on_candle_close(self, symbol: str, timeframe: str, candle):
        """Mum kapanış event handler"""
        if not self._running:
            return
            
        # Günlük sinyal limiti
        if self.signals_today >= settings.trading.max_signals_per_day:
            return
            
        try:
            await self.analyze_symbol(symbol)
        except Exception as e:
            logger.error(f"Analiz hatası {symbol}: {e}")
            await broadcast_log(f"ERROR: {symbol} analiz hatası: {str(e)}")
            
    async def analyze_symbol(self, symbol: str):
        """Sembölü analiz et ve sinyal üret"""
        # Veri al
        df = self.data_provider.get_candles(symbol, settings.trading.primary_timeframe)
        if df is None or len(df) < 50:
            return
            
        # Göstergeleri hesapla
        df = TechnicalAnalyzer.calculate_indicators(df)
        
        # 1. Market Regime Analysis
        # HMM or Classic?
        latest = df.iloc[-1] # Get the latest candle for regime detection
        if self.hmm_detector and len(self.data_provider.get_klines(symbol, '1h')) > 100:
             klines_hmm = self.data_provider.get_klines(symbol, '1h') 
             hmm_regime, hmm_prob = self.hmm_detector.predict_regime(klines_hmm)
             # Basic usage: If HMM says SIDEWAYS, warn user
             regime_result = self.regime_detector.detect(latest) # Still use classic for details
             if hmm_regime != "UNKNOWN":
                 regime_result.regime_name = f"{hmm_regime} (HMM)"
        else:
             regime_result = self.regime_detector.detect(latest)
            
        logger.debug(f"🔍 {symbol} Rejim: {regime_result.regime} (Adx: {regime_result.adx:.1f})")
        
        market_trend = regime_result.regime.value.replace("STRONG_", "")
        
        # Sinyal üret
        signal = self.signal_generator.generate_signal(symbol, df, market_trend)
        if signal is None or signal.signal_type == SignalType.NONE:
            return
            
        # Confidence skoru hesapla
        confidence_result = self.confidence_scorer.calculate_score(
            signal_type=signal.signal_type.value,
            features=signal.features,
            market_trend=market_trend,
            symbol=symbol
        )
        
        # Eşik kontrolü
        if not confidence_result.passed:
            logger.debug(f"❌ {symbol} reddedildi: {confidence_result.total_score}/100")
            return
            
        # Pozisyon açılabilir mi?
        can_open, reason = self.risk_manager.can_open_position(symbol)
        if not can_open:
            logger.warning(f"⚠️ {symbol}: {reason}")
            await broadcast_log(f"WARNING: {symbol} blocked by risk manager: {reason}")
            return
            
        # SİNYAL ONAYLANDI!
        self.signals_today += 1
        
        final_confidence = confidence_result.total_score / 100
        
        # Log to API
        signal_data = {
            "symbol": symbol,
            "type": signal.signal_type.value,
            "confidence": confidence_result.total_score,
            "regime": regime_result.regime.value,
            "entry": signal.entry_price,
            "sl": signal.stop_loss,
            "tp": signal.take_profit,
            "reason": confidence_result.reasoning,
            "timestamp": datetime.now().isoformat()
        }
        await broadcast_signal(signal_data)
        await broadcast_log(f"SIGNAL: {symbol} {signal.signal_type.value} ({confidence_result.total_score}/100)")
        
        # Update Stats on API
        stats = self.risk_manager.get_daily_stats()
        stats["signals_today"] = self.signals_today
        await broadcast_stats(stats)
        
        logger.info("=" * 50)
        logger.info(f"🎯 SİNYAL #{self.signals_today}: {symbol} {signal.signal_type.value}")
        logger.info(f"   📊 Confidence: {confidence_result.total_score}/100")
        logger.info(f"   📈 Rejim: {regime_result.regime.value} (ADX: {regime_result.adx:.1f})")
        logger.info(f"   💰 Entry: {signal.entry_price:.4f}")
        logger.info(f"   🛑 SL: {signal.stop_loss:.4f} | TP: {signal.take_profit:.4f}")
        logger.info(f"   📝 Reason: {confidence_result.reasoning}")
        logger.info("=" * 50)
        
        # TODO: Gerçek trade execution
        # await self.execute_trade(signal, final_confidence)
        

def main():
    """Ana giriş noktası"""
    print("""
    ╔═══════════════════════════════════════════════════════╗
    ║                                                       ║
    ║   ███╗   ██╗███████╗██╗  ██╗██╗   ██╗███████╗         ║
    ║   ████╗  ██║██╔════╝╚██╗██╔╝██║   ██║██╔════╝         ║
    ║   ██╔██╗ ██║█████╗   ╚███╔╝ ██║   ██║███████╗         ║
    ║   ██║╚██╗██║██╔══╝   ██╔██╗ ██║   ██║╚════██║         ║
    ║   ██║ ╚████║███████╗██╔╝ ██╗╚██████╔╝███████║         ║
    ║   ╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝         ║
    ║                                                       ║
    ║              P R O   T R A D I N G   B O T            ║
    ║                                                       ║
    ║   🎯 Target: 100 signals/day | 80%+ win rate          ║
    ║   📊 Modular | AI-Powered | Risk-Managed              ║
    ║                                                       ║
    ╚═══════════════════════════════════════════════════════╝
    """)
    
    bot = NexusPro()
    
    # Signal handler
    def signal_handler(sig, frame):
        logger.info("Interrupt received, shutting down...")
        asyncio.create_task(bot.stop())
        sys.exit(0)
        
    signal.signal(signal.SIGINT, signal_handler)
    
    # Run
    try:
        # Create config for uvicorn
        config = uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="info")
        server = uvicorn.Server(config)
        
        # Run bot and server concurrently
        loop = asyncio.get_event_loop()
        loop.create_task(bot.start())
        loop.run_until_complete(server.serve())
        
    except KeyboardInterrupt:
        pass
        
if __name__ == "__main__":
    main()
