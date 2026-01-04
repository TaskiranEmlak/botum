# freqai_adapter.py (v2.0 - Hybrid Learning from Market Data + Trade History)

import logging
import os
import pandas as pd
import numpy as np
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, Optional, List
import pickle
import threading
import time
from pathlib import Path

# Try to import datasieve/freqtrade dependencies
try:
    import datasieve.transforms as ds
    from datasieve.pipeline import Pipeline
    DATASIEVE_AVAILABLE = True
except ImportError:
    DATASIEVE_AVAILABLE = False
    Pipeline = None # Fallback

try:
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.model_selection import train_test_split
except ImportError:
    print("Critical ML libraries missing for FreqAI.")

logger = logging.getLogger("freqai_adapter")

class FreqAIAdapter:
    """
    FreqAI-Style Adapter with Hybrid Learning:
    1. Market Data (OHLCV) - Continuous Retraining
    2. Trade History (WIN/LOSS) - Supervised from DB
    3. Dissimilarity Index (DI) - Confidence Adjustment
    """
    
    DB_FILE = "trading_signals.db"
    
    def __init__(self, config: Dict):
        self.config = config
        self.freqai_config = config.get("freqai", {})
        
        # Paths
        self.models_path = Path("user_data/models/freqai_retrain")
        self.models_path.mkdir(parents=True, exist_ok=True)
        
        # Settings
        self.model_type = self.freqai_config.get("model_training_parameters", {}).get("model_type", "xgboost")
        self.train_period_days = self.freqai_config.get("train_period_days", 15)
        self.live_retrain_hours = self.freqai_config.get("live_retrain_hours", 1)
        self.di_threshold = self.freqai_config.get("feature_parameters", {}).get("DI_threshold", 0.9)
        self.use_trade_history = self.freqai_config.get("use_trade_history", False)  # UPDATED: Default to False to avoid conflict with GodMode
        
        # State
        self.models: Dict[str, Any] = {}
        self.pipelines: Dict[str, Any] = {}
        self.last_train_time: Dict[str, float] = {}
        self.is_training = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        
        # Memory
        self.di_values_history: Dict[str, list] = {}
        self.trade_outcome_cache: Dict[str, Dict] = {}  # Cache WIN/LOSS stats per symbol
        
        # Data Provider Callback (From StrategyEngine)
        self.data_provider = None
        
        logger.info(f"FreqAIAdapter v2.0 initialized. Model: {self.model_type}, DI: {self.di_threshold}, TradeHistory: {self.use_trade_history}")

    def set_data_provider(self, provider):
        """Set the callable to fetch data: provider(pair, days) -> DataFrame"""
        self.data_provider = provider

    def start(self):
        """Start the background retraining loop"""
        self._thread = threading.Thread(target=self._retrain_loop, daemon=True)
        self._thread.start()
        logger.info("FreqAI background retraining loop started.")

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    def _retrain_loop(self):
        """Background loop to check if models need retraining"""
        while not self._stop_event.is_set():
            try:
                time.sleep(60)  # Check every minute
                
                pairs = self.config.get("exchange", {}).get("pair_whitelist", [])
                
                # Check for manual trigger file
                if os.path.exists("freqai_retrain_trigger.flag"):
                    logger.info("🔥 Manual Retrain Trigger detected!")
                    try:
                        os.remove("freqai_retrain_trigger.flag")
                        self._manual_retrain_task()
                    except Exception as e:
                        logger.error(f"Error handling manal trigger: {e}")

                for pair in pairs:
                    if self._needs_retraining(pair):
                        self._train_model(pair)
                        
            except Exception as e:
                logger.error(f"Error in FreqAI retraining loop: {e}")

    def _needs_retraining(self, pair: str) -> bool:
        """Check if a pair needs retraining based on time"""
        last_train = self.last_train_time.get(pair, 0)
        elapsed_hours = (time.time() - last_train) / 3600
        return elapsed_hours > self.live_retrain_hours

    # =============================================
    # TRADE HISTORY LEARNING (NEW!)
    # =============================================
    def _load_trade_outcomes(self, symbol: str = None) -> pd.DataFrame:
        """
        Load historical trade outcomes from trading_signals.db
        Returns DataFrame with features and WIN/LOSS labels
        """
        try:
            if not os.path.exists(self.DB_FILE):
                logger.warning("No trading_signals.db found for trade history learning.")
                return pd.DataFrame()
            
            conn = sqlite3.connect(self.DB_FILE)
            
            # Query closed trades with features
            query = """
                SELECT 
                    symbol,
                    signal_type,
                    features,
                    closed_pnl_pct,
                    confidence,
                    quality_score,
                    market_regime,
                    timestamp
                FROM signals 
                WHERE status != 'OPEN' 
                AND features IS NOT NULL 
                AND features != '{}'
            """
            
            if symbol:
                # Clean symbol format (BTCUSDT, BTC/USDT -> BTCUSDT)
                clean_symbol = symbol.replace("/", "")
                query += f" AND symbol = '{clean_symbol}'"
            
            query += " ORDER BY timestamp DESC LIMIT 2000"
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if df.empty:
                return pd.DataFrame()
            
            # Parse features JSON and create feature columns
            feature_rows = []
            for _, row in df.iterrows():
                try:
                    features = json.loads(row['features'])
                    features['label'] = 1 if row['closed_pnl_pct'] > 0 else 0  # WIN=1, LOSS=0
                    features['pnl'] = row['closed_pnl_pct']
                    features['original_confidence'] = row['confidence']
                    features['signal_type'] = 1 if row['signal_type'] == 'BUY' else 2
                    feature_rows.append(features)
                except:
                    continue
            
            if not feature_rows:
                return pd.DataFrame()
            
            result_df = pd.DataFrame(feature_rows)
            logger.info(f"Loaded {len(result_df)} trade outcomes for learning (Symbol: {symbol or 'ALL'})")
            return result_df
            
        except Exception as e:
            logger.error(f"Error loading trade outcomes: {e}")
            return pd.DataFrame()
    
    def _calculate_symbol_performance(self, symbol: str) -> Dict[str, Any]:
        """Calculate WIN rate statistics for a specific symbol"""
        try:
            if not os.path.exists(self.DB_FILE):
                return {'win_rate': 0.5, 'total_trades': 0, 'avg_pnl': 0}
            
            clean_symbol = symbol.replace("/", "")
            conn = sqlite3.connect(self.DB_FILE)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                    AVG(closed_pnl_pct) as avg_pnl
                FROM signals 
                WHERE status != 'OPEN' AND symbol = ?
            """, (clean_symbol,))
            
            row = cursor.fetchone()
            conn.close()
            
            total = row[0] or 0
            wins = row[1] or 0
            avg_pnl = row[2] or 0
            
            return {
                'win_rate': (wins / total) if total > 0 else 0.5,
                'total_trades': total,
                'avg_pnl': avg_pnl
            }
        except Exception as e:
            logger.error(f"Error calculating symbol performance: {e}")
            return {'win_rate': 0.5, 'total_trades': 0, 'avg_pnl': 0}

    def _train_model(self, pair: str):
        """Train model for a specific pair using HYBRID data"""
        logger.info(f"Training FreqAI model for {pair} (Hybrid Mode)...")
        self.is_training = True
        
        try:
            # === 1. GET MARKET DATA ===
            df_market = None
            if self.data_provider:
                try:
                    df_market = self.data_provider(pair, self.train_period_days)
                except Exception as e:
                    logger.error(f"Data provider failed for {pair}: {e}")
            
            # Fallback to cache
            if df_market is None or df_market.empty:
                data_path = "training_data_cache.pkl"
                if os.path.exists(data_path):
                    try:
                        with open(data_path, 'rb') as f:
                            all_data = pickle.load(f)
                        df_market = all_data.get(pair)
                    except Exception:
                        pass
            
            if df_market is None or df_market.empty:
                logger.warning(f"No market data available for {pair} training.")
                return

            # === 2. FEATURE ENGINEERING ===
            import importlib.util
            spec = importlib.util.spec_from_file_location("train", "c:/Users/Windows/Desktop/botum/train.py")
            train_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(train_module)
            
            df_features = train_module.create_features(df_market)
            feature_names = train_module.FEATURE_NAMES
            
            df_features = df_features.dropna()
            
            cutoff_date = df_features.index.max() - pd.Timedelta(days=self.train_period_days)
            train_df = df_features[df_features.index >= cutoff_date]
            
            if len(train_df) < 500:
                logger.warning(f"Insufficient market data for {pair} training. Rows: {len(train_df)}")
                return

            # === 3. CREATE LABELS (Market-based) ===
            atr = train_df['atr_14'].values
            close = train_df['close'].values
            high = train_df['high'].values
            low = train_df['low'].values
            
            y_market = train_module.compute_labels_numba(
                high, low, close, atr, 
                train_module.HORIZON_BARS, 
                train_module.ATR_MULTIPLIER
            )
            
            X_market = train_df[feature_names].values
            
            # === 4. LOAD TRADE HISTORY (NEW!) ===
            X_combined = X_market
            y_combined = y_market
            
            if self.use_trade_history:
                df_trades = self._load_trade_outcomes(pair)
                
                if not df_trades.empty and len(df_trades) >= 20:
                    # Extract features from trade history
                    available_features = [f for f in feature_names if f in df_trades.columns]
                    
                    if len(available_features) > len(feature_names) * 0.5:  # At least 50% features available
                        X_trades = df_trades[available_features].fillna(0).values
                        
                        # Pad missing features with zeros
                        if len(available_features) < len(feature_names):
                            padding = np.zeros((len(X_trades), len(feature_names) - len(available_features)))
                            X_trades = np.hstack([X_trades, padding])
                        
                        # Convert WIN/LOSS to trading labels (WIN=BUY signal was correct, etc.)
                        # Simplification: WIN=1 (good signal), LOSS=0 (bad signal), Neutral=0
                        y_trades = df_trades['label'].values
                        
                        # Combine market data with trade history
                        # Give trade history more weight (3x) since it's real performance data
                        for _ in range(3):
                            X_combined = np.vstack([X_combined, X_trades])
                            y_combined = np.concatenate([y_combined, y_trades])
                        
                        logger.info(f"Hybrid Training: {len(X_market)} market samples + {len(X_trades)*3} trade samples")
            
            # === 5. PIPELINE (Scaler + Optional DI) ===
            scaler = MinMaxScaler(feature_range=(-1, 1))
            X_scaled = scaler.fit_transform(X_combined)
            
            # === 6. TRAIN MODEL ===
            model = None
            if self.model_type == 'xgboost':
                model = xgb.XGBClassifier(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=6,
                    objective='multi:softmax',
                    num_class=3,
                    n_jobs=-1,
                    verbosity=0
                )
            elif self.model_type == 'lightgbm':
                model = lgb.LGBMClassifier(
                    n_estimators=500,
                    learning_rate=0.05,
                    num_leaves=31,
                    objective='multiclass',
                    num_class=3,
                    n_jobs=-1,
                    verbose=-1
                )
            
            model.fit(X_scaled, y_combined)
            
            # === 7. SAVE ARTIFACTS ===
            self.models[pair] = model
            self.pipelines[pair] = scaler  # Using just scaler here for simplicity
            self.last_train_time[pair] = time.time()
            
            # Cache symbol performance
            self.trade_outcome_cache[pair] = self._calculate_symbol_performance(pair)
            
            model_path = self.models_path / f"{pair.replace('/', '_')}_model.pkl"
            pipeline_path = self.models_path / f"{pair.replace('/', '_')}_pipeline.pkl"
            
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            with open(pipeline_path, 'wb') as f:
                pickle.dump(scaler, f)
                
            logger.info(f"✅ FreqAI Model for {pair} trained successfully (Hybrid Data).")
            
        except Exception as e:
            logger.error(f"Training failed for {pair}: {e}", exc_info=True)
        finally:
            self.is_training = False

    def predict(self, pair: str, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict using the latest model + Trade History Intelligence
        Returns: {
            'prediction': int (0, 1, 2),
            'confidence': float,
            'di_value': float (distance),
            'trade_history_boost': float (adjustment from past performance)
        }
        """
        result = {
            'prediction': 0,
            'confidence': 0.0,
            'di_value': 0.0,
            'trade_history_boost': 0.0
        }
        
        if pair not in self.models or pair not in self.pipelines:
            # Try load from disk
            try:
                model_path = self.models_path / f"{pair.replace('/', '_')}_model.pkl"
                pipeline_path = self.models_path / f"{pair.replace('/', '_')}_pipeline.pkl"
                
                if model_path.exists() and pipeline_path.exists():
                    with open(model_path, 'rb') as f:
                        self.models[pair] = pickle.load(f)
                    with open(pipeline_path, 'rb') as f:
                        self.pipelines[pair] = pickle.load(f)
                else:
                    return result
            except Exception:
                return result

        try:
            model = self.models[pair]
            scaler = self.pipelines[pair]
            
            # Transform features
            X_trans = scaler.transform(features)
            
            # Predict
            probs = model.predict_proba(X_trans)
            prediction = np.argmax(probs, axis=1)[0]
            confidence = np.max(probs, axis=1)[0]
            
            # === TRADE HISTORY BOOST ===
            # Adjust confidence based on past performance on this symbol
            trade_boost = 0.0
            if pair in self.trade_outcome_cache:
                perf = self.trade_outcome_cache[pair]
                if perf['total_trades'] >= 5:  # Only if we have enough data
                    win_rate = perf['win_rate']
                    
                    if win_rate > 0.6:
                        # Good track record -> Boost confidence
                        trade_boost = (win_rate - 0.5) * 0.2  # Max +10% boost
                        logger.debug(f"FreqAI {pair}: WR {win_rate:.0%} -> Boost +{trade_boost:.2f}")
                    elif win_rate < 0.4:
                        # Bad track record -> Reduce confidence
                        trade_boost = (win_rate - 0.5) * 0.3  # Max -15% penalty
                        logger.debug(f"FreqAI {pair}: WR {win_rate:.0%} -> Penalty {trade_boost:.2f}")
            
            # Apply boost
            final_confidence = max(0.1, min(0.99, confidence + trade_boost))
            
            result = {
                'prediction': int(prediction),
                'confidence': float(final_confidence),
                'di_value': 0.0,  # DI can be calculated separately if needed
                'trade_history_boost': float(trade_boost)
            }
            
            return result
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error for {pair}: {e}")
            return result

    # =============================================
    # DASHBOARD & CONTROL API
    # =============================================
    def get_dashboard_stats(self) -> Dict[str, Any]:
        """Return statistics for the UI Dashboard"""
        return {
            'is_enabled': self.freqai_config.get("enabled", False),
            'model_type': self.model_type,
            'active_models': len(self.models),
            'last_train_times': self.last_train_time,
            'total_models_trained': len(self.last_train_time),
            'di_threshold': self.di_threshold,
            'train_period_days': self.train_period_days,
            'models_list': list(self.models.keys())
        }
    
    def force_retrain_all(self):
        """Manually trigger retraining for all pairs immediately"""
        logger.info("📢 MANUAL TRAINING TRIGGERED from Dashboard!")
        if self._thread and self._thread.is_alive():
            # Run in a separate thread to not block UI
            threading.Thread(target=self._manual_retrain_task).start()
            return True
        return False

    def _manual_retrain_task(self):
        """Task to retrain all models"""
        try:
            pairs = self.config.get("exchange", {}).get("pair_whitelist", [])
            logger.info(f"Force retraining {len(pairs)} pairs...")
            for pair in pairs:
                self._train_model(pair)
            logger.info("✅ Manual retraining completed.")
        except Exception as e:
            logger.error(f"Manual retraining error: {e}")

# Singleton
_freqai_adapter = None

def get_freqai_adapter(config=None):
    global _freqai_adapter
    if _freqai_adapter is None and config:
        _freqai_adapter = FreqAIAdapter(config)
    return _freqai_adapter
