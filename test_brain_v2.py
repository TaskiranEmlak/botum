
import unittest
import json
import os
import shutil
from god_mode_brain import GodModeBrain

class TestGodModeBrainV2(unittest.TestCase):
    def setUp(self):
        # Setup clean environment
        self.config = {
            'strategy': {'god_mode': {'auto_adapt_enabled': True}},
            'filters': {}
        }
        self.memory_path = "god_mode_memory_test.json"
        # Ensure clean start
        if os.path.exists(self.memory_path):
            os.remove(self.memory_path)
            
        self.brain = GodModeBrain(self.config)
        # Hack to redirect memory file for testing
        self.brain.memory_file = self.memory_path
        self.brain.memory = self.brain._load_memory()

    def tearDown(self):
        if os.path.exists(self.memory_path):
            os.remove(self.memory_path)

    def test_state_key_generation(self):
        """Verify context-aware keys"""
        key1 = self.brain._get_state_key('BUY', 0.63, 'STRONG BULL')
        self.assertEqual(key1, 'BULL_BUY_0.6')
        
        key2 = self.brain._get_state_key('SELL', 0.78, 'BEARISH')
        self.assertEqual(key2, 'BEAR_SELL_0.7')
        
        key3 = self.brain._get_state_key('BUY', 0.5, 'SIDEWAYS')
        self.assertEqual(key3, 'SIDEWAYS_BUY_0.5')

    def test_risk_adjusted_reward(self):
        """Verify reward penalties"""
        # Normal Win
        r_win = self.brain._calculate_reward(1.0, True, 1.0)
        self.assertEqual(r_win, 1.0)
        
        # Loss (1.5x penalty)
        r_loss = self.brain._calculate_reward(-1.0, False, 1.0)
        self.assertEqual(r_loss, -1.5) # -1.0 * 1.5
        
        # Stop Loss (1.5x penalty + 0.5 SL penalty)
        # If PnL < -0.9, extra -0.5
        # -2.0 * 1.5 = -3.0. Then - 0.5 = -3.5
        r_sl = self.brain._calculate_reward(-2.0, False, 1.0)
        self.assertEqual(r_sl, -3.5)
        
        # Volatility Penalty (0.8x on win)
        r_vol = self.brain._calculate_reward(1.0, True, 3.0) # High Volatility
        self.assertEqual(r_vol, 0.8)

    def test_context_isolation(self):
        """Verify 'BULL BUY' success doesn't help 'BEAR BUY'"""
        # Teach BULL BUY is GOOD
        for _ in range(5):
            self.brain.learn_from_trade({
                'symbol': 'BTCUSDT',
                'direction': 'BUY',
                'pnl': 2.0,
                'is_win': True,
                'confidence': 0.75,
                'market_regime': 'BULL',
                'features': {'atr_pct': 1.0}
            })
            
        # Teach BEAR BUY is BAD
        for _ in range(5):
             self.brain.learn_from_trade({
                'symbol': 'BTCUSDT',
                'direction': 'BUY',
                'pnl': -2.0,
                'is_win': False,
                'confidence': 0.75,
                'market_regime': 'BEAR',
                'features': {'atr_pct': 1.0}
            })
            
        # Check Q-Values
        q_bull = self.brain.memory['param_q_values'].get('BULL_BUY_0.7', {}).get('value', 0)
        q_bear = self.brain.memory['param_q_values'].get('BEAR_BUY_0.7', {}).get('value', 0)
        
        print(f"Q-BULL: {q_bull}, Q-BEAR: {q_bear}")
        
        self.assertGreater(q_bull, 1.0, "Bullish Buy should have positive Q")
        self.assertLess(q_bear, -1.0, "Bearish Buy should have negative Q")

if __name__ == '__main__':
    unittest.main()
