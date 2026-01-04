
import logging
import time
import pandas as pd
import numpy as np
import shutil
from pathlib import Path
from freqai_adapter import FreqAIAdapter, get_freqai_adapter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_freqai")

def mock_data_provider(pair: str, days: int):
    """Generates a mock dataframe for testing"""
    logger.info(f"Mock Data Provider called for {pair}, days={days}")
    
    # Create 1000 rows of random data
    dates = pd.date_range(end=pd.Timestamp.now(), periods=1000, freq='5min')
    df = pd.DataFrame(index=dates)
    
    # Helper to generate random series
    def rand_series(): return np.random.uniform(10, 100, size=1000)
    
    df['open'] = rand_series()
    df['high'] = df['open'] + np.random.uniform(0, 5, size=1000)
    df['low'] = df['open'] - np.random.uniform(0, 5, size=1000)
    df['close'] = (df['high'] + df['low']) / 2
    df['volume'] = np.random.uniform(1000, 50000, size=1000)
    
    # Feature columns expected by adapter/train.py logic
    # The adapter actually calls create_features from train.py dynamically.
    # We should ensure basic OHLCV is enough if train.py calculates everything from it.
    # Check train.py's create_features.
    # Assuming it creates its own features from OHLCV.
    
    return df

def test_freqai_adapter():
    config = {
        "freqai": {
            "enabled": True,
            "train_period_days": 15,
            "live_retrain_hours": 0.01, # Fast retrain for test
            "feature_parameters": {"DI_threshold": 2.0},
            "model_training_parameters": {"model_type": "xgboost"}
        },
        "exchange": {
            "pair_whitelist": ["BTC/USDT", "ETH/USDT"]
        }
    }
    
    # Clean up old models
    models_path = Path("user_data/models/freqai_retrain")
    if models_path.exists():
        shutil.rmtree(models_path)
    
    adapter = get_freqai_adapter(config)
    adapter.set_data_provider(mock_data_provider)
    
    logger.info("Starting FreqAI Adapter...")
    adapter.start()
    
    # Manual Trigger Training for test (instead of waiting for loop)
    # But loop checks every minute.
    # Let's call _needs_retraining override or just call _train_model directly
    
    # Force retrain
    logger.info("Forcing training for BTC/USDT...")
    adapter._train_model("BTC/USDT")
    
    # Check if model exists
    if "BTC/USDT" in adapter.models:
        logger.info("✅ Model trained and loaded for BTC/USDT")
    else:
        logger.error("❌ Model failed to train")
        return

    # Check Prediction
    logger.info("Testing prediction...")
    
    # Create a feature row (mock)
    # We need to know what features the model expects.
    # Model uses a pipeline.
    # The pipeline transforms features.
    
    # Wait, the adapter's predict method takes a dataframe of features.
    # We need to generate features first.
    # The adapter internally in _train_model calculates features using train.create_features.
    # But in predict(), it expects ALREADY calculated features passed from strategy_engine.
    
    # So we need to emulate strategy engine passing features.
    # Since we don't have easy access to train.create_features return here without running it,
    # let's try to pass a dummy dataframe with correct columns if we know them.
    # Or better: use the mock provider data, run create_features (via same dynamic import hack), and pass a row.
    
    import importlib.util
    spec = importlib.util.spec_from_file_location("train", "c:/Users/Windows/Desktop/botum/train.py")
    train_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_module)
    
    df_mock = mock_data_provider("BTC/USDT", 1).iloc[-50:] # last 50 rows
    features = train_module.create_features(df_mock)
    
    # Take last row as DataFrame
    feat_row = features.iloc[[-1]] 
    
    pred = adapter.predict("BTC/USDT", feat_row)
    logger.info(f"Prediction result: {pred}")
    
    assert 'prediction' in pred
    assert 'confidence' in pred
    assert 'di_value' in pred
    
    logger.info("✅ FreqAI Adapter Test Passed!")
    
    adapter.stop()

if __name__ == "__main__":
    test_freqai_adapter()
