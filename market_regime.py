import pandas as pd
import numpy as np
import logging

logger = logging.getLogger("market_regime")

class MarketRegimeDetector:
    def __init__(self):
        self.regime = "UNKNOWN"
        
    def calculate_adx(self, df, period=14):
        """Calculate ADX manually using pandas"""
        try:
            plus_dm = df['high'].diff()
            minus_dm = df['low'].diff()
            plus_dm[plus_dm < 0] = 0
            minus_dm[minus_dm > 0] = 0
            
            tr1 = pd.DataFrame(df['high'] - df['low'])
            tr2 = pd.DataFrame(abs(df['high'] - df['close'].shift(1)))
            tr3 = pd.DataFrame(abs(df['low'] - df['close'].shift(1)))
            frames = [tr1, tr2, tr3]
            tr = pd.concat(frames, axis=1, join='inner').max(axis=1)
            atr = tr.rolling(period).mean()
            
            plus_di = 100 * (plus_dm.ewm(alpha=1/period).mean() / atr)
            minus_di = 100 * (abs(minus_dm).ewm(alpha=1/period).mean() / atr)
            dx = (abs(plus_di - minus_di) / abs(plus_di + minus_di)) * 100
            adx = dx.rolling(period).mean()
            return adx
        except Exception as e:
            logger.error(f"ADX calculation error: {e}")
            return pd.Series(np.zeros(len(df)))

    def calculate_bollinger_width(self, df, period=20, std_dev=2):
        """Calculate Bollinger Band Width"""
        try:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            upper = sma + (std * std_dev)
            lower = sma - (std * std_dev)
            width = (upper - lower) / sma
            return width
        except Exception as e:
            logger.error(f"BB Width calculation error: {e}")
            return pd.Series(np.zeros(len(df)))

    def detect_regime(self, df: pd.DataFrame) -> str:
        """
        Detects the market regime based on technical indicators.
        Returns:
            'TRENDING_BULL': Strong upward trend
            'TRENDING_BEAR': Strong downward trend
            'RANGING': Sideways market
            'HIGH_VOLATILITY': Dangerous/Chaotic market
        """
        if df is None or len(df) < 50:
            return "UNKNOWN"
            
        try:
            # 1. Calculate Indicators
            close = df['close']
            ema20 = close.ewm(span=20, adjust=False).mean()
            ema50 = close.ewm(span=50, adjust=False).mean()
            ema200 = close.ewm(span=200, adjust=False).mean()
            
            adx = self.calculate_adx(df).iloc[-1]
            bb_width = self.calculate_bollinger_width(df).iloc[-1]
            
            current_close = close.iloc[-1]
            current_ema20 = ema20.iloc[-1]
            current_ema50 = ema50.iloc[-1]
            current_ema200 = ema200.iloc[-1]
            
            # 2. Define Thresholds
            ADX_TREND_THRESHOLD = 25
            BB_WIDTH_VOLATILITY_THRESHOLD = 0.10 # %10 width is high for crypto scalping
            
            # 3. Logic Tree
            
            # Check Volatility First
            if bb_width > BB_WIDTH_VOLATILITY_THRESHOLD:
                return "HIGH_VOLATILITY"
                
            # Check Trend Strength
            if adx > ADX_TREND_THRESHOLD:
                # Determine Direction
                if current_ema20 > current_ema50 > current_ema200:
                    return "TRENDING_BULL"
                elif current_ema20 < current_ema50 < current_ema200:
                    return "TRENDING_BEAR"
                else:
                    # ADX high but EMAs mixed -> Choppy Trend
                    return "HIGH_VOLATILITY"
            else:
                # Low ADX -> Ranging
                return "RANGING"
                
        except Exception as e:
            logger.error(f"Regime detection error: {e}")
            return "UNKNOWN"
