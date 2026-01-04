import pandas as pd
import numpy as np
import logging

logger = logging.getLogger("smc_analyzer")

class SMCAnalyzer:
    def __init__(self):
        pass
        
    def find_order_blocks(self, df: pd.DataFrame, lookback=50) -> dict:
        """
        Identifies potential Order Blocks.
        Returns a dict with 'bullish' and 'bearish' OBs (price levels).
        """
        if df is None or len(df) < lookback:
            return {'bullish': [], 'bearish': []}
            
        bullish_obs = []
        bearish_obs = []
        
        try:
            # Simple logic: 
            # Bullish OB: Bearish candle followed by strong bullish move (engulfing or large body)
            # Bearish OB: Bullish candle followed by strong bearish move
            
            for i in range(len(df) - lookback, len(df) - 2):
                curr = df.iloc[i]
                next_candle = df.iloc[i+1]
                
                # Candle properties
                is_bearish = curr['close'] < curr['open']
                is_bullish = curr['close'] > curr['open']
                
                next_is_bullish = next_candle['close'] > next_candle['open']
                next_is_bearish = next_candle['close'] < next_candle['open']
                
                # Bullish OB Detection
                if is_bearish and next_is_bullish:
                    # Check if next candle engulfs or is strong
                    if next_candle['close'] > curr['open']: # Engulfing
                        # Store the OB zone (Open to Low of the bearish candle)
                        bullish_obs.append({
                            'top': curr['open'],
                            'bottom': curr['low'],
                            'index': i,
                            'timestamp': curr.name
                        })
                        
                # Bearish OB Detection
                if is_bullish and next_is_bearish:
                    if next_candle['close'] < curr['open']: # Engulfing
                        bearish_obs.append({
                            'top': curr['high'],
                            'bottom': curr['open'],
                            'index': i,
                            'timestamp': curr.name
                        })
                        
            # Filter: Only keep recent/unmitigated ones (Simplified: just last 3)
            return {
                'bullish': bullish_obs[-3:], 
                'bearish': bearish_obs[-3:]
            }
            
        except Exception as e:
            logger.error(f"Order Block detection error: {e}")
            return {'bullish': [], 'bearish': []}

    def find_fvg(self, df: pd.DataFrame) -> dict:
        """
        Identifies Fair Value Gaps (Imbalances).
        """
        if df is None or len(df) < 3:
            return {'bullish': [], 'bearish': []}
            
        bullish_fvgs = []
        bearish_fvgs = []
        
        try:
            # Iterate through candles
            # We need i, i-1, i-2. So start from index 2.
            for i in range(len(df) - 20, len(df)): # Check last 20 candles
                candle_current = df.iloc[i]     # Candle 3
                # candle_middle = df.iloc[i-1]  # Candle 2 (The big move)
                candle_prev = df.iloc[i-2]      # Candle 1
                
                # Bullish FVG: Low of Candle 3 > High of Candle 1
                if candle_current['low'] > candle_prev['high']:
                    gap_size = candle_current['low'] - candle_prev['high']
                    if gap_size > (candle_current['close'] * 0.001): # Min 0.1% gap to be significant
                        bullish_fvgs.append({
                            'top': candle_current['low'],
                            'bottom': candle_prev['high'],
                            'index': i-1
                        })
                        
                # Bearish FVG: High of Candle 3 < Low of Candle 1
                if candle_current['high'] < candle_prev['low']:
                    gap_size = candle_prev['low'] - candle_current['high']
                    if gap_size > (candle_current['close'] * 0.001):
                        bearish_fvgs.append({
                            'top': candle_prev['low'],
                            'bottom': candle_current['high'],
                            'index': i-1
                        })
                        
            return {
                'bullish': bullish_fvgs[-3:], # Return last 3
                'bearish': bearish_fvgs[-3:]
            }
            
        except Exception as e:
            logger.error(f"FVG detection error: {e}")
            return {'bullish': [], 'bearish': []}

    def check_liquidity_grab(self, df: pd.DataFrame, lookback=20) -> str:
        """
        Detects if the current candle performed a liquidity grab (Swing Failure Pattern).
        Returns: 'BULLISH_GRAB', 'BEARISH_GRAB', or None
        """
        if df is None or len(df) < lookback:
            return None
            
        try:
            current = df.iloc[-1]
            prev_candles = df.iloc[-lookback:-1]
            
            lowest_low = prev_candles['low'].min()
            highest_high = prev_candles['high'].max()
            
            # Bullish Grab: Price dipped below lowest low but closed above it
            if current['low'] < lowest_low and current['close'] > lowest_low:
                return "BULLISH_GRAB"
                
            # Bearish Grab: Price went above highest high but closed below it
            if current['high'] > highest_high and current['close'] < highest_high:
                return "BEARISH_GRAB"
                
            return None
            
        except Exception as e:
            logger.error(f"Liquidity grab check error: {e}")
            return None
