# 🧠 GOD MODE BRAIN - Ultra Akıllı Self-Learning Trading AI
# v1.0 - Real Q-Learning + Bayesian Optimization + Whale Detection

import json
import os
import sqlite3
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
import random

logger = logging.getLogger("god_mode_brain")

# NEXUS AI entegrasyonu
try:
    from nexus_ai import get_nexus_ai, NexusAI
    NEXUS_AI_AVAILABLE = True
except ImportError:
    NEXUS_AI_AVAILABLE = False

# Paths
DB_PATH = "trading_signals.db"
CONFIG_PATH = "config.json"
BRAIN_MEMORY_PATH = "god_mode_memory.json"

class GodModeBrain:
    """
    Gerçek öğrenen AI beyin - Her işlem sonrası adapte olur
    
    Özellikler:
    1. Q-Learning: Her parametre-sonuç kombinasyonu için skor
    2. BUY/SELL ayrı performans takibi
    3. Parametre etki analizi
    4. Whale pattern tanıma
    5. Order book imbalance öğrenme
    6. Saatlik/günlük strateji adaptasyonu
    """
    
    def __init__(self):
        self.memory = self._load_memory()
        self.config = self._load_config()
        
        # Q-Learning parameters
        self.learning_rate = 0.15  # Alpha - how fast we learn
        self.discount_factor = 0.9  # Gamma - future reward importance
        self.exploration_rate = 0.1  # Epsilon - exploration vs exploitation
        
        # Adaptive thresholds
        self.min_samples_for_decision = 30  # 5 → 30 (istatistiksel anlam için)
        self.confidence_adjustment_rate = 0.02
        self.max_confidence_change = 0.15
        
        # Performance tracking
        self._init_performance_tracking()
        
        # NEXUS AI entegrasyonu
        self.nexus_ai: Optional[NexusAI] = None
        self._init_nexus_ai()
        
        logger.info("🧠 GOD MODE BRAIN initialized - Real AI Learning Active")
    
    def _init_performance_tracking(self):
        """Initialize performance tracking structures"""
        if 'direction_performance' not in self.memory:
            self.memory['direction_performance'] = {
                'BUY': {'wins': 0, 'losses': 0, 'total_pnl': 0.0, 'trades': []},
                'SELL': {'wins': 0, 'losses': 0, 'total_pnl': 0.0, 'trades': []}
            }
        
        if 'param_q_values' not in self.memory:
            self.memory['param_q_values'] = {}
        
        if 'hourly_performance' not in self.memory:
            self.memory['hourly_performance'] = {str(h): {'wins': 0, 'losses': 0, 'pnl': 0.0} for h in range(24)}
        
        if 'market_regime_performance' not in self.memory:
            self.memory['market_regime_performance'] = {
                'BULL': {'buy_wins': 0, 'buy_losses': 0, 'sell_wins': 0, 'sell_losses': 0},
                'BEAR': {'buy_wins': 0, 'buy_losses': 0, 'sell_wins': 0, 'sell_losses': 0},
                'SIDEWAYS': {'buy_wins': 0, 'buy_losses': 0, 'sell_wins': 0, 'sell_losses': 0},
                'VOLATILE': {'buy_wins': 0, 'buy_losses': 0, 'sell_wins': 0, 'sell_losses': 0}
            }
        
        if 'whale_patterns' not in self.memory:
            self.memory['whale_patterns'] = []
        
        if 'order_book_insights' not in self.memory:
            self.memory['order_book_insights'] = {
                'high_imbalance_results': [],  # imbalance > 0.6 results
                'low_imbalance_results': []    # imbalance < 0.4 results
            }
        
        if 'total_learning_cycles' not in self.memory:
            self.memory['total_learning_cycles'] = 0
        
        # === SYMBOL AUTO-BLACKLIST SİSTEMİ ===
        # Sürekli zarar eden sembolleri otomatik olarak kara listeye alır
        # Bu sistem şunları yapar:
        # 1. Her sembol için performans istatistiği tutar (win/loss/pnl)
        # 2. Win rate < %30 veya ortalama PnL < -%1 ise blacklist'e ekler
        # 3. Blacklist'teki semboller için sinyal üretilmez
        # 4. Blacklist her 24 saatte bir sıfırlanır (şans ver)
        if 'symbol_performance' not in self.memory:
            # Her sembol için: {wins, losses, total_pnl, last_trade_time}
            self.memory['symbol_performance'] = {}
        
        if 'symbol_blacklist' not in self.memory:
            # Kara listedeki semboller: {symbol: {reason, added_time, stats}}
            self.memory['symbol_blacklist'] = {}
        
        if 'blacklist_last_reset' not in self.memory:
            # Son blacklist reset zamanı (günde 1 reset)
            self.memory['blacklist_last_reset'] = datetime.now().isoformat()
        
        if 'timeout_patterns' not in self.memory:
            # TIMEOUT olan trade'lerin saatlik istatistiği
            self.memory['timeout_patterns'] = {}
    
    def _init_nexus_ai(self):
        """NEXUS AI modülünü başlat"""
        if not NEXUS_AI_AVAILABLE:
            logger.info("ℹ️ god_mode_brain: NEXUS AI modülü bulunamadı")
            return
        
        try:
            ai_config = self.config.get('ai_settings', {})
            if ai_config.get('enabled') and ai_config.get('groq_api_key'):
                self.nexus_ai = get_nexus_ai(ai_config)
                logger.info("🧠 god_mode_brain: NEXUS AI Pattern Learning aktif")
            else:
                logger.info("ℹ️ god_mode_brain: NEXUS AI devre dışı")
        except Exception as e:
            logger.warning(f"NEXUS AI başlatma hatası: {e}")
    
    async def analyze_trade_pattern_with_ai(self, trade_data: Dict) -> Optional[Dict]:
        """
        Trade sonrası AI ile pattern analizi yap.
        Kazanan/kaybeden pattern'leri öğren.
        
        Returns:
            AI'ın öğrendiği pattern hakkındaki görüşleri
        """
        if not self.nexus_ai:
            return None
        
        try:
            import asyncio
            
            # Trade özet bilgileri
            symbol = trade_data.get('symbol', 'UNKNOWN')
            direction = trade_data.get('type', 'BUY')
            pnl = trade_data.get('pnl', 0)
            confidence = trade_data.get('confidence', 0.5)
            features = trade_data.get('features', {})
            result = "WIN" if pnl > 0 else "LOSS"
            
            # AI'ya pattern analizi için sor
            prompt = f"""Trade sonucu analizi - Bu pattern'den ne öğrenmeliyiz?

TRADE BİLGİSİ:
- Sembol: {symbol}
- Yön: {direction}
- Sonuç: {result}
- PnL: {pnl:+.2f}%
- AI Güven: %{confidence*100:.0f}

TEKNİK VERİLER:
- RSI: {features.get('rsi_14', 50):.1f}
- Stoch K: {features.get('stoch_k', 50):.1f}
- ADX: {features.get('adx_14', 25):.1f}
- ATR%: {features.get('atr_pct', 1):.2f}
- Volume Ratio: {features.get('volume_ratio', 1):.1f}x

Bu pattern'den ne öğrenmeliyiz? JSON cevap: 
{{"lesson": "max 30 kelime", "confidence_should_be": "higher/lower/same", "avoid_similar": true/false}}"""

            response = await self.nexus_ai._call_ai(prompt)
            
            # Parse
            start = response.find('{')
            end = response.rfind('}') + 1
            if start != -1 and end > start:
                import json
                data = json.loads(response[start:end])
                
                lesson = data.get('lesson', '')
                if lesson:
                    logger.info(f"🧠 AI PATTERN LEARNING: {symbol} {result} | {lesson[:50]}")
                    
                    # Memory'ye kaydet
                    if 'ai_lessons' not in self.memory:
                        self.memory['ai_lessons'] = []
                    
                    self.memory['ai_lessons'].append({
                        'timestamp': datetime.now().isoformat(),
                        'symbol': symbol,
                        'direction': direction,
                        'result': result,
                        'pnl': pnl,
                        'lesson': lesson,
                        'confidence_advice': data.get('confidence_should_be', 'same'),
                        'avoid': data.get('avoid_similar', False)
                    })
                    
                    # Son 100 lesson'ı tut
                    self.memory['ai_lessons'] = self.memory['ai_lessons'][-100:]
                    self._save_memory()
                    
                return data
            
            return None
            
        except Exception as e:
            logger.debug(f"AI pattern analiz hatası: {e}")
            return None
    
    def _load_config(self) -> Dict:
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Config load error: {e}")
            return {}
    
    def _save_config(self):
        try:
            # Backup first
            backup_path = f"config.json.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            logger.info("🧠 Config updated by GOD MODE")
        except Exception as e:
            logger.error(f"Config save error: {e}")
    
    def _load_memory(self) -> Dict:
        if os.path.exists(BRAIN_MEMORY_PATH):
            try:
                with open(BRAIN_MEMORY_PATH, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {}
    
    def _save_memory(self):
        try:
            # Atomic Write: Önce geçici dosyaya yaz, sonra ismini değiştir
            # Bu sayede yazma sırasında elektrik kesilse bile asıl dosya bozulmaz
            temp_path = f"{BRAIN_MEMORY_PATH}.tmp"
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(self.memory, f, indent=2, ensure_ascii=False)
            
            # Atomic replace operasyonu
            os.replace(temp_path, BRAIN_MEMORY_PATH)
            
        except Exception as e:
            logger.error(f"Memory save error: {e}")
    
    # ===== CORE LEARNING METHODS =====
    
    def learn_from_trade(self, trade_data: Dict):
        """
        Her işlem sonucu bu fonksiyonla öğrenilir
        
        trade_data: {
            'symbol': str,
            'direction': 'BUY' | 'SELL',
            'pnl': float,
            'is_win': bool,
            'result': 'WIN' | 'LOSS' | 'TIMEOUT',  # NEW: TIMEOUT support
            'confidence': float,
            'quality_score': float,
            'entry_price': float,
            'exit_price': float,
            'market_regime': str,
            'features': dict,
            'order_book_imbalance': float (optional),
            'timestamp': str
        }
        """
        try:
            direction = trade_data.get('direction', 'BUY')
            pnl = trade_data.get('pnl', 0.0)
            result = trade_data.get('result', 'WIN' if pnl > 0 else 'LOSS')
            is_win = trade_data.get('is_win', pnl > 0)
            confidence = trade_data.get('confidence', 0.5)
            market_regime = trade_data.get('market_regime', 'SIDEWAYS')
            hour = datetime.now().hour
            symbol = trade_data.get('symbol', 'UNKNOWN')
            
            # === TIMEOUT TRACKING (YENİ!) ===
            if result == 'TIMEOUT':
                # Timeout pattern'lerini ayrıca takip et
                if 'timeout_patterns' not in self.memory:
                    self.memory['timeout_patterns'] = {}
                
                # Saate göre timeout istatistiği
                hour_key = str(hour)
                if hour_key not in self.memory['timeout_patterns']:
                    self.memory['timeout_patterns'][hour_key] = {'count': 0, 'symbols': []}
                
                self.memory['timeout_patterns'][hour_key]['count'] += 1
                if symbol not in self.memory['timeout_patterns'][hour_key]['symbols']:
                    self.memory['timeout_patterns'][hour_key]['symbols'].append(symbol)
                
                # Timeout'u LOSS gibi işle ama ekstra ceza
                is_win = False
                pnl = -1.0  # Timeout = -1% ceza
                
                logger.info(f"⏱️ TIMEOUT ÖĞRENME: {symbol} Saat:{hour} | Toplam timeout bu saat: {self.memory['timeout_patterns'][hour_key]['count']}")
            
            # 1. Direction Performance Update
            self._update_direction_performance(direction, pnl, is_win)
            
            # 2. Hourly Performance Update
            self._update_hourly_performance(hour, pnl, is_win)
            
            # 3. Market Regime Learning
            self._update_market_regime_performance(market_regime, direction, is_win)
            
            # 4. Q-Value Update for parameters
            self._update_q_values(trade_data)
            
            # 5. Order Book Insight (if available)
            if 'order_book_imbalance' in trade_data:
                self._learn_order_book_pattern(trade_data['order_book_imbalance'], pnl, is_win)
            
            # 6. Increment learning cycle
            self.memory['total_learning_cycles'] = self.memory.get('total_learning_cycles', 0) + 1
            
            # 7. Auto-adapt if enough data
            if self.memory['total_learning_cycles'] % 5 == 0:
                self._auto_adapt_parameters()
            
            # === 8. SYMBOL PERFORMANCE TRACKING & AUTO-BLACKLIST ===
            # Her sembolün performansını takip et ve kötü olanları kara listeye al
            # Bu sistem şunları kontrol eder:
            # - Win rate < %30 (minimum 5 trade sonrası)
            # - Ortalama PnL < -%1 (sürekli zarar)
            # - Ardışık 3+ loss (losing streak)
            self._update_symbol_performance(symbol, pnl, is_win, result)
            self._evaluate_symbol_for_blacklist(symbol)
            
            # Günlük blacklist reset kontrolü
            self._check_blacklist_reset()
            
            self._save_memory()
            
            result_emoji = "⏱️" if result == "TIMEOUT" else "🧠"
            logger.info(f"{result_emoji} GOD MODE LEARNED: {direction} | {result} | PnL: {pnl:+.2f}% | Cycle: {self.memory['total_learning_cycles']}")
            
        except Exception as e:
            logger.error(f"Learning error: {e}")
    
    def _update_direction_performance(self, direction: str, pnl: float, is_win: bool):
        """Track BUY vs SELL performance separately"""
        perf = self.memory['direction_performance'][direction]
        
        if is_win:
            perf['wins'] += 1
        else:
            perf['losses'] += 1
        
        perf['total_pnl'] += pnl
        perf['trades'].append({
            'pnl': pnl,
            'timestamp': datetime.now().isoformat(),
            'is_win': is_win
        })
        
        # Keep only last 100 trades per direction
        if len(perf['trades']) > 100:
            perf['trades'] = perf['trades'][-100:]
    
    def _update_hourly_performance(self, hour: int, pnl: float, is_win: bool):
        """Track performance by hour"""
        h_perf = self.memory['hourly_performance'][str(hour)]
        if is_win:
            h_perf['wins'] += 1
        else:
            h_perf['losses'] += 1
        h_perf['pnl'] += pnl
    
    def _update_market_regime_performance(self, regime: str, direction: str, is_win: bool):
        """Track which direction works best in which market condition"""
        if regime not in self.memory['market_regime_performance']:
            self.memory['market_regime_performance'][regime] = {
                'buy_wins': 0, 'buy_losses': 0, 'sell_wins': 0, 'sell_losses': 0
            }
        
        r_perf = self.memory['market_regime_performance'][regime]
        key = f"{direction.lower()}_{'wins' if is_win else 'losses'}"
        r_perf[key] = r_perf.get(key, 0) + 1
    
    # ===== CONTEXT-AWARE LEARNING LOGIC (BRAIN V2) =====
    
    def _get_state_key(self, direction: str, confidence: float, market_regime: str) -> str:
        """
        Creates a context-aware state key.
        Format: REGIME_DIRECTION_CONFIDENCE_BUCKET
        Example: BULL_BUY_0.7
        """
        # Bucket confidence (0.63 -> 0.6)
        conf_bucket = int(confidence * 10) / 10
        
        # Normalize regime
        regime = str(market_regime).upper()
        if 'SIDEWAYS' in regime or 'NEUTRAL' in regime:
            regime = 'SIDEWAYS'
        elif 'BULL' in regime:
            regime = 'BULL'
        elif 'BEAR' in regime:
            regime = 'BEAR'
        else:
            regime = 'VOLATILE'
            
        return f"{regime}_{direction}_{conf_bucket}"

    def _calculate_reward(self, pnl: float, is_win: bool, volatility: float, duration_minutes: float = 0) -> float:
        """
        Risk-Adjusted Reward Function
        Reward = PnL - Penalties
        """
        reward = pnl
        
        # 1. RISK PENALTY (Drawdown)
        # Losing 2% is worse than winning 2% because of recovery math
        if pnl < 0:
            reward *= 1.5  # Losses are 1.5x more painful
            
            # Stop Loss Punishment
            if pnl < -0.9: # Assuming SL is around 1%
                reward -= 0.5 # Extra penalty for hitting SL
        
        # 2. VOLATILITY ADJUSTMENT
        # High volatility makes luck a bigger factor. Reduce reward slightly.
        if volatility > 2.0:
            reward *= 0.8
            
        # 3. DURATION BONUS/PENALTY (Optional)
        # We prefer faster trades? Or longer trends? 
        # For now, neutral.
        
        return reward

    def learn_from_trade(self, trade_data: Dict):
        """
        Brain v2 Learning Implementation
        """
        try:
            symbol = trade_data.get('symbol', 'UNKNOWN')
            direction = trade_data.get('direction', 'BUY')
            pnl = trade_data.get('pnl', 0.0)
            is_win = trade_data.get('is_win', pnl > 0)
            confidence = trade_data.get('confidence', 0.5)
            market_regime = trade_data.get('market_regime', 'SIDEWAYS')
            volatility = trade_data.get('features', {}).get('atr_pct', 1.0)
            hour = datetime.now().hour
            result = trade_data.get('result', 'WIN' if is_win else 'LOSS')

            # 1. Update Basic Stats
            self._update_direction_performance(direction, pnl, is_win)
            self._update_hourly_performance(hour, pnl, is_win)
            self._update_market_regime_performance(market_regime, direction, is_win)
            
            # 2. Update Symbol Performance & Blacklist (Existing logic)
            self._update_symbol_performance(symbol, pnl, is_win, result)
            self._evaluate_symbol_for_blacklist(symbol)
            self._check_blacklist_reset()

            # 3. CONTEXT-AWARE Q-LEARNING
            state_key = self._get_state_key(direction, confidence, market_regime)
            reward = self._calculate_reward(pnl, is_win, volatility)
            
            # Update Q-Value
            q_values = self.memory['param_q_values']
            if state_key not in q_values:
                q_values[state_key] = {'value': 0.0, 'count': 0}
            
            old_q = q_values[state_key]['value']
            # Q(s,a) = Q(s,a) + α * (reward - Q(s,a))
            new_q = old_q + self.learning_rate * (reward - old_q)
            
            q_values[state_key]['value'] = new_q
            q_values[state_key]['count'] += 1
            
            # Increment learning cycle
            self.memory['total_learning_cycles'] = self.memory.get('total_learning_cycles', 0) + 1
            
            self._save_memory()
            
            result_emoji = "🧠"
            logger.info(f"{result_emoji} BRAIN v2 LEARNED: {state_key} | Result: {result} | Reward: {reward:.2f} | New Q: {new_q:.2f}")
            
        except Exception as e:
            logger.error(f"Learning error: {e}")

    # ... (Other helper methods remain, but auto_adapt needs update or removal if it conflicts) ...

    def should_take_signal(self, signal_data: Dict) -> Tuple[bool, str, float]:
        """
        Brain v2 Decision Logic: Context-Aware
        """
        direction = signal_data.get('direction', 'BUY')
        confidence = signal_data.get('confidence', 0.5)
        market_regime = signal_data.get('market_regime', 'SIDEWAYS')
        
        # 1. Get Contextual Q-Value
        state_key = self._get_state_key(direction, confidence, market_regime)
        q_values = self.memory.get('param_q_values', {})
        
        adjusted_conf = confidence
        
        if state_key in q_values:
            q_data = q_values[state_key]
            q_val = q_data['value']
            count = q_data['count']
            
            # 2. Safety Gating (Minimum Samples)
            if count >= 5:
                # If Q-Value is very bad, VETO
                if q_val < -0.5:
                    return False, f"BRAIN VETO: {state_key} has bad history (Q={q_val:.2f})", confidence
                
                # If Q-Value is good, BOOST
                if q_val > 0.5:
                    adjusted_conf = min(0.99, confidence + 0.05)
                    return True, f"BRAIN BOOST: {state_key} is profitable (Q={q_val:.2f})", adjusted_conf
                    
                # If Q-Value is mediocre negative, PENALIZE confidence
                if q_val < -0.1:
                    adjusted_conf = max(0.4, confidence - 0.05)
                    return True, f"BRAIN CAUTION: {state_key} slightly negative (Q={q_val:.2f})", adjusted_conf

        # 3. Fallback / Cold Start
        # If we don't know this context yet, rely on global direction stats (safeguard)
        dir_perf = self.memory['direction_performance'][direction]
        dir_total = dir_perf['wins'] + dir_perf['losses']
        
        if dir_total > 20: # Global safeguard only after 20 trades
            win_rate = dir_perf['wins'] / dir_total
            if win_rate < 0.35:
                 return False, f"GLOBAL VETO: {direction} win rate too low ({win_rate:.1%})", confidence

        return True, "BRAIN: Exploring / Neutral", adjusted_conf
    
    def get_optimal_tp_sl(self, direction: str, volatility: float) -> Tuple[float, float]:
        """
        Öğrenilmiş verilere göre optimal TP/SL hesapla
        """
        # Base values
        base_tp = 1.5
        base_sl = 1.0
        
        dir_perf = self.memory['direction_performance'][direction]
        trades = dir_perf.get('trades', [])
        
        if len(trades) >= 10:
            # Calculate average winning PnL
            winning_pnls = [t['pnl'] for t in trades if t['is_win']]
            losing_pnls = [abs(t['pnl']) for t in trades if not t['is_win']]
            
            if winning_pnls:
                avg_win = np.mean(winning_pnls)
                # Set TP slightly below average win to capture more
                base_tp = max(0.8, min(2.5, avg_win * 0.9))
            
            if losing_pnls:
                avg_loss = np.mean(losing_pnls)
                # Set SL to limit losses
                base_sl = max(0.5, min(1.5, avg_loss * 0.8))
        
        # Adjust for volatility
        vol_factor = 1 + (volatility / 100)
        
        return round(base_tp * vol_factor, 2), round(base_sl * vol_factor, 2)
    
    def get_direction_stats(self) -> Dict:
        """Get current BUY vs SELL performance stats"""
        stats = {}
        
        for direction in ['BUY', 'SELL']:
            perf = self.memory['direction_performance'][direction]
            total = perf['wins'] + perf['losses']
            
            stats[direction] = {
                'total_trades': total,
                'wins': perf['wins'],
                'losses': perf['losses'],
                'win_rate': (perf['wins'] / total * 100) if total > 0 else 0,
                'total_pnl': perf['total_pnl'],
                'avg_pnl': perf['total_pnl'] / total if total > 0 else 0
            }
        
        return stats
    
    def get_learning_summary(self) -> str:
        """Get a summary of what has been learned"""
        cycles = self.memory.get('total_learning_cycles', 0)
        q_count = len(self.memory.get('param_q_values', {}))
        
        stats = self.get_direction_stats()
        
        summary = f"""
[BRAIN] GOD MODE LEARNING SUMMARY
==================================
Total Learning Cycles: {cycles}
Q-Value States Learned: {q_count}

BUY Performance:
  Trades: {stats['BUY']['total_trades']} | Win Rate: {stats['BUY']['win_rate']:.1f}% | PnL: {stats['BUY']['total_pnl']:+.2f}%

SELL Performance:
  Trades: {stats['SELL']['total_trades']} | Win Rate: {stats['SELL']['win_rate']:.1f}% | PnL: {stats['SELL']['total_pnl']:+.2f}%
"""
        return summary
    
    def test_learning(self):
        """Test the learning mechanism"""
        print("[TEST] Testing GOD MODE BRAIN Learning...")
        
        # Simulate some trades
        test_trades = [
            {'direction': 'BUY', 'pnl': 1.2, 'is_win': True, 'confidence': 0.65},
            {'direction': 'BUY', 'pnl': 0.8, 'is_win': True, 'confidence': 0.60},
            {'direction': 'SELL', 'pnl': -1.0, 'is_win': False, 'confidence': 0.55},
            {'direction': 'SELL', 'pnl': -0.9, 'is_win': False, 'confidence': 0.58},
            {'direction': 'BUY', 'pnl': 1.5, 'is_win': True, 'confidence': 0.70},
        ]
        
        for trade in test_trades:
            self.learn_from_trade(trade)
        
        print(self.get_learning_summary())
        print("[OK] Learning test complete!")
    
    def learn_from_database(self, db_path: str = None) -> int:
        """
        Veritabanindaki tum kapanmis islemlerden ogren.
        Bu fonksiyon bot baslatildiginda veya manuel cagrildiginda 
        gecmis tum islemlerden ogrenme saglar.
        
        Returns: Ogrenileen islem sayisi
        """
        if db_path is None:
            db_path = DB_PATH
        
        learned_count = 0
        
        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            
            # Kapanmis tum sinyalleri cek
            cur.execute('''
                SELECT 
                    symbol, 
                    signal_type, 
                    closed_pnl_pct, 
                    confidence, 
                    quality_score,
                    market_regime,
                    status,
                    close_time
                FROM signals 
                WHERE status NOT LIKE '%OPEN%' 
                AND closed_pnl_pct IS NOT NULL
                ORDER BY close_time ASC
            ''')
            
            rows = cur.fetchall()
            conn.close()
            
            if not rows:
                logger.info("Veritabaninda kapanmis sinyal bulunamadi.")
                return 0
            
            logger.info(f"[BRAIN] Veritabanindan {len(rows)} kapanmis sinyal yukleniyor...")
            
            for row in rows:
                symbol, signal_type, pnl, confidence, quality_score, market_regime, status, close_time = row
                
                # Null degerleri varsayilanlarla degistir
                pnl = pnl or 0.0
                confidence = confidence or 0.5
                quality_score = quality_score or 50.0
                market_regime = market_regime or 'SIDEWAYS'
                signal_type = signal_type or 'BUY'
                
                # is_win belirle
                is_win = pnl > 0
                
                # Trade verisini olustur
                trade_data = {
                    'symbol': symbol,
                    'direction': signal_type,
                    'pnl': pnl,
                    'is_win': is_win,
                    'confidence': confidence,
                    'quality_score': quality_score,
                    'market_regime': market_regime,
                    'timestamp': close_time or datetime.now().isoformat()
                }
                
                # Sessizce ogren (her islem icin log basma)
                try:
                    direction = trade_data.get('direction', 'BUY')
                    
                    # 1. Direction Performance Update
                    self._update_direction_performance(direction, pnl, is_win)
                    
                    # 2. Hourly Performance - close_time'dan saat al
                    try:
                        if close_time:
                            hour = datetime.fromisoformat(close_time.replace('Z', '+00:00')).hour
                        else:
                            hour = 12  # Varsayilan
                    except:
                        hour = 12
                    self._update_hourly_performance(hour, pnl, is_win)
                    
                    # 3. Market Regime Learning
                    self._update_market_regime_performance(market_regime, direction, is_win)
                    
                    # 4. Q-Value Update
                    self._update_q_values(trade_data)
                    
                    # 5. Increment learning cycle
                    self.memory['total_learning_cycles'] = self.memory.get('total_learning_cycles', 0) + 1
                    
                    learned_count += 1
                    
                except Exception as e:
                    logger.debug(f"Tek sinyal ogrenim hatasi: {e}")
                    continue
            
            # Hafizayi kaydet
            self._save_memory()
            
            # Auto-adapt'i calistir
            self._auto_adapt_parameters()
            
            logger.info(f"[BRAIN] Veritabanindan {learned_count} islemden ogrenildi!")
            logger.info(self.get_learning_summary())
            
            return learned_count
            
        except Exception as e:
            logger.error(f"Veritabanindan ogrenme hatasi: {e}")
            return 0
    
    def reset_memory(self):
        """Hafizayi sifirla - Yeniden ogrenmek icin"""
        self.memory = {}
        self._init_performance_tracking()
        self._save_memory()
        logger.info("[BRAIN] Hafiza sifirlandi. Yeniden ogrenim icin hazir.")

    async def perform_deep_learning_analysis(self) -> Dict:
        """
        KULLANICI TALEBİ: "Toplu Öğrenme" (Batch Learning)
        Tüm geçmiş işlemleri analiz et, Groq'a sor ve filtreleri optimize et.
        """
        logger.info("🧠 DEEP LEARNING SESSION STARTED...")
        
        # 1. Load fresh data from DB
        self.learn_from_database(DB_PATH)
        
        # 2. Calculate Stats
        stats = self.get_direction_stats()
        regime_stats = self.memory.get('market_regime_performance', {})
        hourly_stats = self.memory.get('hourly_performance', {})
        
        # 3. Construct Deep Prompt
        prompt = f"""DEEP TRADING STRATEGY OPTIMIZATION REQUEST
        
        CURRENT PERFORMANCE SUMMARY:
        -----------------------------
        BUY TRADES:
        - Total: {stats['BUY']['total_trades']}
        - Win Rate: {stats['BUY']['win_rate']:.1f}%
        - PnL: {stats['BUY']['total_pnl']:.2f}%
        
        SELL TRADES:
        - Total: {stats['SELL']['total_trades']}
        - Win Rate: {stats['SELL']['win_rate']:.1f}%
        - PnL: {stats['SELL']['total_pnl']:.2f}%
        
        MARKET REGIME PERFORMANCE:
        - BULL: {json.dumps(regime_stats.get('BULL', {}))}
        - BEAR: {json.dumps(regime_stats.get('BEAR', {}))}
        - SIDEWAYS: {json.dumps(regime_stats.get('SIDEWAYS', {}))}
        
        OBJECTIVE:
        Analyze this data and suggest CONCRETE configuration changes to maximize profit.
        Strategies to consider:
        1. Should we disable SELLs in certain regimes (e.g. Sideways)?
        2. Should we increase MIN_CONFIDENCE thresholds?
        3. Is there a specific hour of day that loses money?

        RESPONSE FORMAT (JSON ONLY):
        {{
            "analysis_summary": "Brief analysis of why we are losing/winning (max 50 words)",
            "suggested_changes": {{
                 "MIN_CONFIDENCE_HIGH": 0.xx,
                 "MIN_CONFIDENCE_MEDIUM": 0.xx,
                 "DISABLE_SELL_IN_NEUTRAL": true/false,
                 "current_hour_action": "boost/penalty/none"
            }},
            "reasoning": "Why these changes?"
        }}
        """
        
        # 4. Call AI
        result = {"status": "skipped", "message": "Nexus AI not available"}
        
        if self.nexus_ai:
            try:
                response = await self.nexus_ai._call_ai(prompt)
                
                # Parse JSON
                start = response.find('{')
                end = response.rfind('}') + 1
                if start != -1 and end > start:
                    data = json.loads(response[start:end])
                    logger.info(f"🧠 AI ANALİZİ TAMAMLANDI: {data.get('analysis_summary')}")
                    
                    # Apply Changes
                    changes = data.get('suggested_changes', {})
                    filters = self.config.get('filters', {})
                    
                    applied_changes = []
                    for key, value in changes.items():
                        if key in filters or key == "DISABLE_SELL_IN_NEUTRAL": # Allow new keys
                            old_val = filters.get(key)
                            filters[key] = value
                            applied_changes.append(f"{key}: {old_val} -> {value}")
                    
                    if applied_changes:
                        self.config['filters'] = filters
                        self._save_config()
                        logger.info(f"✅ AI TARAFINDAN UYGULANAN DEĞİŞİKLİKLER: {applied_changes}")
                    
                    result = data
            except Exception as e:
                logger.error(f"Deep learning error: {e}")
                result = {"status": "error", "message": str(e)}
        
        logger.info("🧠 DEEP LEARNING SESSION COMPLETED.")
        return result


    # ========================================================================
    # SYMBOL AUTO-BLACKLIST SİSTEMİ
    # ========================================================================
    # Bu sistem sürekli zarar eden sembolleri otomatik olarak engeller
    # Profesyonel hedge fonlarında kullanılan "asset filtering" tekniğine benzer
    # Amaç: Kötü performans gösteren varlıklardan kaçınarak genel portföy
    # performansını artırmak
    # ========================================================================
    
    def _update_symbol_performance(self, symbol: str, pnl: float, is_win: bool, result: str):
        """
        Her trade sonrası sembol performansını güncelle
        
        Bu metod şunları yapar:
        1. Sembol yoksa yeni kayıt oluşturur
        2. Win/Loss sayacını günceller
        3. Toplam PnL'i günceller
        4. Son trade zamanını kaydeder
        5. Ardışık loss sayısını takip eder (losing streak)
        """
        if symbol not in self.memory['symbol_performance']:
            # Yeni sembol kaydı oluştur
            self.memory['symbol_performance'][symbol] = {
                'wins': 0,               # Toplam kazanç sayısı
                'losses': 0,             # Toplam kayıp sayısı
                'timeouts': 0,           # Toplam timeout sayısı
                'total_pnl': 0.0,        # Toplam PnL yüzdesi
                'trades': [],            # Son 20 trade PnL listesi
                'consecutive_losses': 0,  # Ardışık kayıp sayısı
                'last_trade_time': None,  # Son işlem zamanı
                'best_pnl': 0.0,         # En iyi trade
                'worst_pnl': 0.0         # En kötü trade
            }
        
        perf = self.memory['symbol_performance'][symbol]
        
        # İstatistikleri güncelle
        if result == 'TIMEOUT':
            perf['timeouts'] += 1
            perf['losses'] += 1
            perf['consecutive_losses'] += 1
        elif is_win:
            perf['wins'] += 1
            perf['consecutive_losses'] = 0  # Ardışık loss sıfırla
        else:
            perf['losses'] += 1
            perf['consecutive_losses'] += 1
        
        # PnL istatistikleri
        perf['total_pnl'] += pnl
        perf['trades'].append(pnl)
        if len(perf['trades']) > 20:  # Son 20 trade'i tut
            perf['trades'].pop(0)
        
        # Best/Worst güncelle
        perf['best_pnl'] = max(perf['best_pnl'], pnl)
        perf['worst_pnl'] = min(perf['worst_pnl'], pnl)
        
        # Zaman damgası
        perf['last_trade_time'] = datetime.now().isoformat()
    
    def _evaluate_symbol_for_blacklist(self, symbol: str):
        """
        Sembolün blacklist'e eklenmesi gerekip gerekmediğini değerlendir
        
        Blacklist kriterleri (HERHANGİ BİRİ yeterli):
        1. Win rate < %30 (minimum 5 trade sonrası)
        2. Ortalama PnL < -%1 (minimum 5 trade sonrası)
        3. Ardışık 4+ loss (losing streak)
        4. Timeout oranı > %40 (stagnant coin)
        
        Bu kriterler profesyonel risk yönetimi standartlarına dayanır.
        Amaç: Kötü performans gösteren varlıklardan erken çıkmak.
        """
        if symbol not in self.memory['symbol_performance']:
            return
        
        perf = self.memory['symbol_performance'][symbol]
        total_trades = perf['wins'] + perf['losses']
        
        # Minimum trade sayısı kontrolü
        if total_trades < 5:
            return  # Yeterli veri yok, henüz değerlendirme yapma
        
        blacklist_reason = None
        
        # Kriter 1: Düşük win rate
        win_rate = perf['wins'] / total_trades if total_trades > 0 else 0
        if win_rate < 0.30:
            blacklist_reason = f"Düşük Win Rate: {win_rate*100:.1f}% < 30%"
        
        # Kriter 2: Negatif ortalama PnL
        avg_pnl = perf['total_pnl'] / total_trades if total_trades > 0 else 0
        if avg_pnl < -1.0:
            blacklist_reason = f"Negatif Avg PnL: {avg_pnl:.2f}% < -1%"
        
        # Kriter 3: Ardışık loss (losing streak)
        if perf['consecutive_losses'] >= 4:
            blacklist_reason = f"Losing Streak: {perf['consecutive_losses']} ardışık kayıp"
        
        # Kriter 4: Yüksek timeout oranı
        timeout_rate = perf['timeouts'] / total_trades if total_trades > 0 else 0
        if timeout_rate > 0.40:
            blacklist_reason = f"Yüksek Timeout: {timeout_rate*100:.1f}% > 40%"
        
        # Blacklist'e ekle
        if blacklist_reason and symbol not in self.memory['symbol_blacklist']:
            self.memory['symbol_blacklist'][symbol] = {
                'reason': blacklist_reason,
                'added_time': datetime.now().isoformat(),
                'stats': {
                    'win_rate': win_rate,
                    'avg_pnl': avg_pnl,
                    'total_trades': total_trades,
                    'consecutive_losses': perf['consecutive_losses'],
                    'timeout_rate': timeout_rate
                }
            }
            logger.warning(f"🚫 AUTO-BLACKLIST: {symbol} kara listeye eklendi! Sebep: {blacklist_reason}")
            logger.warning(f"   └─ Stats: WR={win_rate*100:.1f}%, AvgPnL={avg_pnl:.2f}%, Trades={total_trades}")
    
    def _check_blacklist_reset(self):
        """
        Günlük blacklist reset kontrolü
        
        Blacklist'in amacı geçici korumadır, kalıcı yasaklama değil.
        Her 24 saatte bir tüm blacklist sıfırlanır ve semboller
        yeni bir şans alır. Bu, geçici kötü performansın kalıcı
        olarak engellenmesini önler.
        
        NOT: Sembol tekrar kötü performans gösterirse yeniden eklenir.
        """
        last_reset_str = self.memory.get('blacklist_last_reset', '')
        if not last_reset_str:
            self.memory['blacklist_last_reset'] = datetime.now().isoformat()
            return
        
        try:
            last_reset = datetime.fromisoformat(last_reset_str)
            now = datetime.now()
            
            # 24 saat geçti mi?
            hours_since_reset = (now - last_reset).total_seconds() / 3600
            
            if hours_since_reset >= 24:
                blacklist_count = len(self.memory['symbol_blacklist'])
                if blacklist_count > 0:
                    logger.info(f"🔄 BLACKLIST RESET: {blacklist_count} sembol kara listeden çıkarıldı (24 saat doldu)")
                    self.memory['symbol_blacklist'] = {}
                
                self.memory['blacklist_last_reset'] = now.isoformat()
                
        except Exception as e:
            logger.error(f"Blacklist reset error: {e}")
            self.memory['blacklist_last_reset'] = datetime.now().isoformat()
    
    def is_blacklisted(self, symbol: str) -> Tuple[bool, Optional[str]]:
        """
        Sembolün kara listede olup olmadığını kontrol et
        
        Returns:
            (is_blacklisted, reason)
            - is_blacklisted: True ise sembol engelli
            - reason: Engellenme sebebi (None ise engelli değil)
        
        Bu metod strategy_engine tarafından sinyal üretilmeden önce
        çağrılmalıdır. Eğer True dönerse, sinyal iptal edilmelidir.
        """
        if symbol in self.memory.get('symbol_blacklist', {}):
            reason = self.memory['symbol_blacklist'][symbol].get('reason', 'Unknown')
            return (True, reason)
        return (False, None)
    
    def get_blacklist_stats(self) -> Dict:
        """Blacklist istatistiklerini döndür (Dashboard için)"""
        blacklist = self.memory.get('symbol_blacklist', {})
        symbol_perf = self.memory.get('symbol_performance', {})
        
        return {
            'blacklist_count': len(blacklist),
            'blacklisted_symbols': list(blacklist.keys()),
            'tracked_symbols': len(symbol_perf),
            'worst_performers': sorted(
                [(s, p['total_pnl']) for s, p in symbol_perf.items() 
                 if p['wins'] + p['losses'] >= 3],
                key=lambda x: x[1]
            )[:5]  # En kötü 5 sembol
        }


# Order Book Analysis Helper
class OrderBookAnalyzer:
    """Analyze order book for whale detection and imbalance"""
    
    @staticmethod
    def calculate_imbalance(bids: List, asks: List, depth: int = 10) -> float:
        """
        Calculate bid/ask imbalance
        > 0.6 = Strong buying pressure (favor LONG)
        < 0.4 = Strong selling pressure (favor SHORT)
        """
        try:
            total_bids = sum([float(b[1]) for b in bids[:depth]])
            total_asks = sum([float(a[1]) for a in asks[:depth]])
            
            if total_bids + total_asks == 0:
                return 0.5
            
            imbalance = total_bids / (total_bids + total_asks)
            return round(imbalance, 3)
        except:
            return 0.5
    
    @staticmethod
    def detect_whale_orders(bids: List, asks: List, threshold: float = 3.0) -> Dict:
        """
        Detect unusually large orders (whales)
        threshold: How many times larger than average to be considered whale
        """
        result = {'bid_whales': [], 'ask_whales': [], 'whale_bias': 'NEUTRAL'}
        
        try:
            # Calculate average order size
            bid_sizes = [float(b[1]) for b in bids[:20]]
            ask_sizes = [float(a[1]) for a in asks[:20]]
            
            if not bid_sizes or not ask_sizes:
                return result
            
            avg_bid = np.mean(bid_sizes)
            avg_ask = np.mean(ask_sizes)
            
            # Find whale orders
            for b in bids[:10]:
                if float(b[1]) > avg_bid * threshold:
                    result['bid_whales'].append({'price': b[0], 'size': b[1]})
            
            for a in asks[:10]:
                if float(a[1]) > avg_ask * threshold:
                    result['ask_whales'].append({'price': a[0], 'size': a[1]})
            
            # Determine bias
            bid_whale_vol = sum([float(w['size']) for w in result['bid_whales']])
            ask_whale_vol = sum([float(w['size']) for w in result['ask_whales']])
            
            if bid_whale_vol > ask_whale_vol * 1.5:
                result['whale_bias'] = 'BULLISH'
            elif ask_whale_vol > bid_whale_vol * 1.5:
                result['whale_bias'] = 'BEARISH'
            
            return result
        except:
            return result
    



# Singleton instance
_brain_instance = None

def get_brain() -> GodModeBrain:
    """Get the singleton brain instance"""
    global _brain_instance
    if _brain_instance is None:
        _brain_instance = GodModeBrain()
    return _brain_instance


if __name__ == "__main__":
    brain = GodModeBrain()
    brain.test_learning()
