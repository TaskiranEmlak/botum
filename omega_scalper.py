# ==========================================================
# omega_scalper.py - OMEGA SCALPER Trading Strategy
# ==========================================================
#
# AMAÇ:
# Order Flow Imbalance + Volatility Breakout + RSI Extreme
# kombinasyonu ile yüksek kaliteli scalping sinyalleri üretmek.
#
# YENİLİKÇİ ÖZELLİKLER:
# 1. Real-time Order Book Analysis (OFI)
# 2. Adaptive Position Sizing
# 3. Time-of-Day Filter
# 4. Anti-Spoofing Detection
#

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# === CONFIGURATION ===

@dataclass
class OmegaConfig:
    """OMEGA SCALPER konfigürasyonu"""
    # Order Flow Imbalance thresholds
    ofi_sell_threshold: float = -0.3  # OFI < -0.3 = Strong sell pressure
    ofi_buy_threshold: float = 0.3    # OFI > 0.3 = Strong buy pressure
    
    # RSI extreme thresholds
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    
    # Volatility thresholds
    min_bb_width: float = 2.0  # Minimum BB width for entry
    min_atr_pct: float = 0.5   # Minimum ATR % for volatility
    
    # Volume confirmation
    volume_surge_multiplier: float = 1.5  # Volume > SMA * 1.5
    
    # Momentum (son N bar)
    momentum_bars: int = 5
    
    # Position sizing
    base_position_size: float = 1.0
    max_position_multiplier: float = 2.0
    min_position_multiplier: float = 0.5
    
    # TP/SL
    take_profit_pct: float = 1.0    # %1 TP
    stop_loss_pct: float = 0.5      # %0.5 SL (2:1 R/R)
    trailing_activation: float = 0.5  # %0.5'te trailing aktif
    trailing_callback: float = 0.3    # %0.3 callback
    
    # Time filters (UTC hours)
    active_hours_start: int = 6   # 06:00 UTC
    active_hours_end: int = 22    # 22:00 UTC
    
    # Anti-spoofing
    spoofing_detection_enabled: bool = True
    max_order_imbalance_ratio: float = 10.0  # Suspicious if > 10x


class SignalType(Enum):
    NONE = 0
    BUY = 1
    SELL = 2


@dataclass
class OmegaSignal:
    """OMEGA sinyal yapısı"""
    signal_type: SignalType
    confidence: float
    ofi_score: float
    rsi: float
    bb_width: float
    volume_surge: bool
    momentum: float
    position_multiplier: float
    take_profit: float
    stop_loss: float
    reasoning: str


class OrderFlowAnalyzer:
    """Order Book Imbalance Analyzer"""
    
    def __init__(self, depth_levels: int = 10):
        self.depth_levels = depth_levels
        self.ofi_history = []
        self.max_history = 100
    
    def calculate_ofi(self, bids: list, asks: list) -> float:
        """
        Order Flow Imbalance hesapla
        OFI = (Bid Volume - Ask Volume) / (Bid Volume + Ask Volume)
        
        Returns: -1.0 to 1.0
        """
        if not bids or not asks:
            return 0.0
        
        # Top N levels
        bid_volume = sum(float(b[1]) for b in bids[:self.depth_levels])
        ask_volume = sum(float(a[1]) for a in asks[:self.depth_levels])
        
        total = bid_volume + ask_volume
        if total == 0:
            return 0.0
        
        ofi = (bid_volume - ask_volume) / total
        
        # History for smoothing
        self.ofi_history.append(ofi)
        if len(self.ofi_history) > self.max_history:
            self.ofi_history.pop(0)
        
        return ofi
    
    def get_smoothed_ofi(self, window: int = 5) -> float:
        """EMA smoothed OFI"""
        if len(self.ofi_history) < window:
            return self.ofi_history[-1] if self.ofi_history else 0.0
        
        # Simple EMA
        weights = np.exp(np.linspace(-1., 0., window))
        weights /= weights.sum()
        
        return np.dot(weights, self.ofi_history[-window:])
    
    def detect_spoofing(self, bids: list, asks: list) -> bool:
        """
        Spoofing tespiti
        Çok büyük tek taraflı emirler şüpheli
        """
        if not bids or not asks:
            return False
        
        # Calculate max single order vs average
        bid_volumes = [float(b[1]) for b in bids[:self.depth_levels]]
        ask_volumes = [float(a[1]) for a in asks[:self.depth_levels]]
        
        max_bid = max(bid_volumes) if bid_volumes else 0
        max_ask = max(ask_volumes) if ask_volumes else 0
        avg_bid = np.mean(bid_volumes) if bid_volumes else 1
        avg_ask = np.mean(ask_volumes) if ask_volumes else 1
        
        # Suspicious if single order is 10x average
        bid_suspicious = max_bid > avg_bid * 10
        ask_suspicious = max_ask > avg_ask * 10
        
        return bid_suspicious or ask_suspicious


class VolatilityBreakoutDetector:
    """Volatility Breakout Detection"""
    
    def __init__(self):
        self.bb_history = []
        self.atr_history = []
    
    def analyze(self, features: pd.Series) -> Dict:
        """
        Volatilite analizi
        """
        bb_width = features.get('bb_width', 0)
        atr_pct = features.get('atr_pct', 0)
        
        # BB squeeze detection (düşük volatilite sonrası patlama)
        self.bb_history.append(bb_width)
        if len(self.bb_history) > 20:
            self.bb_history.pop(0)
        
        avg_bb = np.mean(self.bb_history) if self.bb_history else bb_width
        bb_expanding = bb_width > avg_bb * 1.2
        
        return {
            'bb_width': bb_width,
            'atr_pct': atr_pct,
            'bb_expanding': bb_expanding,
            'is_volatile': bb_width > 2.0 or atr_pct > 0.5
        }


class MomentumAnalyzer:
    """Momentum Analysis"""
    
    def __init__(self, bars: int = 5):
        self.bars = bars
        self.price_history = []
    
    def update(self, close: float):
        """Fiyat güncelle"""
        self.price_history.append(close)
        if len(self.price_history) > self.bars + 1:
            self.price_history.pop(0)
    
    def get_momentum(self) -> float:
        """
        Son N bar momentum
        Returns: Negative = düşüş, Positive = yükseliş
        """
        if len(self.price_history) < 2:
            return 0.0
        
        returns = []
        for i in range(1, len(self.price_history)):
            ret = (self.price_history[i] - self.price_history[i-1]) / self.price_history[i-1]
            returns.append(ret)
        
        return sum(returns) * 100  # Percentage
    
    def is_exhausted_up(self, threshold: float = 1.0) -> bool:
        """Yukarı momentum tükenmiş mi? (SELL için)"""
        return self.get_momentum() > threshold
    
    def is_exhausted_down(self, threshold: float = -1.0) -> bool:
        """Aşağı momentum tükenmiş mi? (BUY için)"""
        return self.get_momentum() < threshold


class OmegaScalper:
    """
    OMEGA SCALPER - Yenilikçi Trading Stratejisi
    
    Order Flow Imbalance + Volatility Breakout + RSI Extreme
    """
    
    def __init__(self, config: OmegaConfig = None):
        self.config = config or OmegaConfig()
        self.ofi_analyzer = OrderFlowAnalyzer()
        self.volatility_detector = VolatilityBreakoutDetector()
        self.momentum_analyzer = MomentumAnalyzer(self.config.momentum_bars)
        
        # Statistics
        self.signals_generated = 0
        self.signals_by_type = {'BUY': 0, 'SELL': 0}
        
        # Memory file
        self.memory_file = 'omega_scalper_memory.json'
        self._load_memory()
        
        logger.info("🚀 OMEGA SCALPER initialized - Advanced Scalping AI Active")
    
    def _load_memory(self):
        """Hafızayı yükle"""
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, 'r') as f:
                    data = json.load(f)
                    self.signals_generated = data.get('signals_generated', 0)
                    self.signals_by_type = data.get('signals_by_type', {'BUY': 0, 'SELL': 0})
            except:
                pass
    
    def _save_memory(self):
        """Hafızayı kaydet"""
        try:
            with open(self.memory_file, 'w') as f:
                json.dump({
                    'signals_generated': self.signals_generated,
                    'signals_by_type': self.signals_by_type,
                    'last_update': datetime.now().isoformat()
                }, f, indent=2)
        except:
            pass
    
    def is_active_hour(self) -> bool:
        """Trading saatleri kontrolü"""
        hour = datetime.utcnow().hour
        return self.config.active_hours_start <= hour < self.config.active_hours_end
    
    def analyze(self, 
                symbol: str,
                features: pd.Series,
                order_book: Dict = None) -> OmegaSignal:
        """
        Ana analiz fonksiyonu
        
        Args:
            symbol: Trading sembolü
            features: Teknik göstergeler (RSI, BB width, volume, etc.)
            order_book: {'bids': [...], 'asks': [...]}
        
        Returns:
            OmegaSignal
        """
        # Default signal
        no_signal = OmegaSignal(
            signal_type=SignalType.NONE,
            confidence=0.0,
            ofi_score=0.0,
            rsi=features.get('rsi_14', 50),
            bb_width=features.get('bb_width', 0),
            volume_surge=False,
            momentum=0.0,
            position_multiplier=1.0,
            take_profit=self.config.take_profit_pct,
            stop_loss=self.config.stop_loss_pct,
            reasoning="No signal"
        )
        
        # Time filter
        if not self.is_active_hour():
            return no_signal._replace(reasoning="Outside active hours")
        
        # Extract features
        rsi = features.get('rsi_14', 50)
        bb_width = features.get('bb_width', 0)
        atr_pct = features.get('atr_pct', 0)
        volume_ratio = features.get('volume_ratio', 1.0)
        close = features.get('close', 0)
        
        # Update momentum
        if close > 0:
            self.momentum_analyzer.update(close)
        momentum = self.momentum_analyzer.get_momentum()
        
        # Volume surge check
        volume_surge = volume_ratio > self.config.volume_surge_multiplier
        
        # Volatility analysis
        vol_data = self.volatility_detector.analyze(features)
        is_volatile = vol_data['is_volatile']
        
        # Order Flow Imbalance
        ofi = 0.0
        spoofing_detected = False
        if order_book:
            bids = order_book.get('bids', [])
            asks = order_book.get('asks', [])
            ofi = self.ofi_analyzer.calculate_ofi(bids, asks)
            
            if self.config.spoofing_detection_enabled:
                spoofing_detected = self.ofi_analyzer.detect_spoofing(bids, asks)
        
        # Smoothed OFI for better signal
        smoothed_ofi = self.ofi_analyzer.get_smoothed_ofi()
        
        # === SIGNAL GENERATION ===
        
        reasons = []
        confidence = 0.0
        signal_type = SignalType.NONE
        
        # SELL Signal Conditions
        sell_conditions = {
            'ofi_bearish': smoothed_ofi < self.config.ofi_sell_threshold,
            'rsi_overbought': rsi > self.config.rsi_overbought,
            'volume_surge': volume_surge,
            'is_volatile': is_volatile,
            'momentum_exhausted': momentum > 0.5,  # Yukarı momentum tükenmiş
            'no_spoofing': not spoofing_detected
        }
        
        sell_score = sum(1 for v in sell_conditions.values() if v)
        
        # BUY Signal Conditions
        buy_conditions = {
            'ofi_bullish': smoothed_ofi > self.config.ofi_buy_threshold,
            'rsi_oversold': rsi < self.config.rsi_oversold,
            'volume_surge': volume_surge,
            'is_volatile': is_volatile,
            'momentum_exhausted': momentum < -0.5,  # Aşağı momentum tükenmiş
            'no_spoofing': not spoofing_detected
        }
        
        buy_score = sum(1 for v in buy_conditions.values() if v)
        
        # Minimum 5/6 koşul sağlanmalı (SIKILAŞTIRILDI: 4 → 5)
        min_conditions = 5
        
        if sell_score >= min_conditions and sell_score > buy_score:
            signal_type = SignalType.SELL
            confidence = sell_score / 6.0
            reasons = [k for k, v in sell_conditions.items() if v]
            
        elif buy_score >= min_conditions and buy_score > sell_score:
            signal_type = SignalType.BUY
            confidence = buy_score / 6.0
            reasons = [k for k, v in buy_conditions.items() if v]
        
        if signal_type == SignalType.NONE:
            return no_signal._replace(
                ofi_score=smoothed_ofi,
                momentum=momentum,
                reasoning=f"Insufficient conditions (SELL: {sell_score}/6, BUY: {buy_score}/6)"
            )
        
        # Adaptive Position Sizing based on OFI strength
        ofi_strength = abs(smoothed_ofi)
        if ofi_strength > 0.5:
            position_multiplier = min(self.config.max_position_multiplier, 1.0 + ofi_strength)
        elif ofi_strength < 0.2:
            position_multiplier = max(self.config.min_position_multiplier, ofi_strength * 2)
        else:
            position_multiplier = 1.0
        
        # Update statistics
        self.signals_generated += 1
        self.signals_by_type[signal_type.name] += 1
        self._save_memory()
        
        # Log signal
        logger.info(
            f"🎯 OMEGA SIGNAL: {symbol} {signal_type.name} | "
            f"Conf: {confidence:.2f} | OFI: {smoothed_ofi:+.3f} | RSI: {rsi:.1f} | "
            f"Pos: {position_multiplier:.2f}x | Reasons: {', '.join(reasons)}"
        )
        
        return OmegaSignal(
            signal_type=signal_type,
            confidence=confidence,
            ofi_score=smoothed_ofi,
            rsi=rsi,
            bb_width=bb_width,
            volume_surge=volume_surge,
            momentum=momentum,
            position_multiplier=position_multiplier,
            take_profit=self.config.take_profit_pct,
            stop_loss=self.config.stop_loss_pct,
            reasoning=f"OMEGA: {', '.join(reasons)}"
        )
    
    def get_stats(self) -> Dict:
        """İstatistikleri döndür"""
        return {
            'total_signals': self.signals_generated,
            'by_type': self.signals_by_type,
            'config': {
                'ofi_sell_threshold': self.config.ofi_sell_threshold,
                'ofi_buy_threshold': self.config.ofi_buy_threshold,
                'rsi_overbought': self.config.rsi_overbought,
                'rsi_oversold': self.config.rsi_oversold
            }
        }


# Singleton instance
_omega_instance = None

def get_omega_scalper() -> OmegaScalper:
    """Get or create OMEGA SCALPER instance"""
    global _omega_instance
    if _omega_instance is None:
        _omega_instance = OmegaScalper()
    return _omega_instance


# Test
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    omega = get_omega_scalper()
    
    # Test features
    test_features = pd.Series({
        'rsi_14': 78.5,
        'bb_width': 2.5,
        'atr_pct': 0.8,
        'volume_ratio': 1.8,
        'close': 100.0
    })
    
    # Test order book
    test_order_book = {
        'bids': [[99.5, 100], [99.4, 150], [99.3, 200]],
        'asks': [[100.5, 50], [100.6, 30], [100.7, 20]]
    }
    
    signal = omega.analyze('TESTUSDT', test_features, test_order_book)
    print(f"Signal: {signal}")
    print(f"Stats: {omega.get_stats()}")
