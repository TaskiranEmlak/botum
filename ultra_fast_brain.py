# -*- coding: utf-8 -*-
"""
ULTRA FAST BRAIN - En Gelismis Hizli Karar AI Sistemi
=====================================================
v2.0 - Thompson Sampling + Ensemble Learning + Online Adaptation

OZELLIKLER:
1. Thompson Sampling (Multi-Armed Bandit) - Uncertainty-aware hizli karar
2. Online Learning - Her islemde aninda guncelleme (batch yok)
3. Sliding Window - Son N isleme gore dinamik adaptasyon
4. Feature Hashing - Hizli pattern eslesme (O(1) lookup)
5. Ensemble Decision - Birden fazla modelin oyu
6. Risk-Aware Position Sizing - Performansa gore pozisyon buyuklugu
7. Momentum Detection - Trend takibi ile sinyal guclendirme

SINYAL DUSURMUYOR:
- Sinyali reddetme yerine confidence adjustment
- Kotu performans = kucuk pozisyon, iyi performans = buyuk pozisyon
- Her sinyal islenir, sadece risk yonetimi degisir
"""

import json
import os
import sqlite3
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict, deque
import hashlib
import random
import math

logger = logging.getLogger("ultra_fast_brain")

# Paths
DB_PATH = "trading_signals.db"
CONFIG_PATH = "config.json"
ULTRA_BRAIN_MEMORY_PATH = "ultra_brain_memory.json"


class ThompsonSampler:
    """
    Thompson Sampling ile Multi-Armed Bandit
    Her 'arm' bir karar secenegidir (ornegin: BUY_HIGH_CONF, SELL_LOW_CONF, vb.)
    
    Beta dagilimi kullanir - uncertainty'yi dogal olarak modeller
    """
    
    def __init__(self):
        # Her arm icin alpha (basari) ve beta (basarisizlik) sayilari
        # Prior: Beta(1, 1) = Uniform distribution (bilgisiz baslangic)
        self.arms = defaultdict(lambda: {'alpha': 1, 'beta': 1})
    
    def get_expected_reward(self, arm_id: str) -> float:
        """Bir arm'in beklenen odul degeri (mean of Beta distribution)"""
        arm = self.arms[arm_id]
        return arm['alpha'] / (arm['alpha'] + arm['beta'])
    
    def sample(self, arm_id: str) -> float:
        """Thompson Sampling - Beta dagilimdan ornekle"""
        arm = self.arms[arm_id]
        return np.random.beta(arm['alpha'], arm['beta'])
    
    def update(self, arm_id: str, reward: float):
        """
        Arm'i guncelle
        reward: 0-1 arasi (0 = tam basarisiz, 1 = tam basarili)
        """
        # Reward'u 0-1 arasina normalize et
        normalized_reward = max(0, min(1, (reward + 2) / 4))  # -2 ile +2 arasini 0-1'e map et
        
        # Beta dagilimi guncelle
        self.arms[arm_id]['alpha'] += normalized_reward
        self.arms[arm_id]['beta'] += (1 - normalized_reward)
    
    def get_best_arm(self, arm_ids: List[str]) -> str:
        """Thompson Sampling ile en iyi arm'i sec"""
        samples = {arm: self.sample(arm) for arm in arm_ids}
        return max(samples, key=samples.get)
    
    def get_confidence_interval(self, arm_id: str) -> Tuple[float, float]:
        """95% guven araligi"""
        arm = self.arms[arm_id]
        alpha, beta = arm['alpha'], arm['beta']
        # Beta dagiliminin %2.5 ve %97.5 percentile'lari
        low = np.percentile(np.random.beta(alpha, beta, 1000), 2.5)
        high = np.percentile(np.random.beta(alpha, beta, 1000), 97.5)
        return low, high
    
    def to_dict(self) -> Dict:
        return dict(self.arms)
    
    def from_dict(self, data: Dict):
        for arm_id, values in data.items():
            self.arms[arm_id] = values


class FeatureHasher:
    """
    Feature Hashing ile hizli pattern eslesme
    Herhangi bir feature kombinasyonunu sabit boyutlu vektore donusturur
    O(1) lookup zamani
    """
    
    def __init__(self, n_features: int = 1024):
        self.n_features = n_features
        self.pattern_stats = defaultdict(lambda: {'wins': 0, 'losses': 0, 'total_pnl': 0.0})
    
    def hash_features(self, features: Dict) -> str:
        """Feature dictionary'yi hash'e cevir"""
        # Onemli feature'lari sec ve bucket'la
        key_parts = []
        
        # RSI bucket (10'luk araliklar)
        if 'rsi_14' in features:
            rsi_bucket = int(features['rsi_14'] / 10) * 10
            key_parts.append(f"RSI_{rsi_bucket}")
        
        # Trend direction
        if 'trend_strength' in features:
            trend = 'UP' if features.get('trend_strength', 0) > 0.3 else 'DOWN' if features.get('trend_strength', 0) < -0.3 else 'FLAT'
            key_parts.append(f"TREND_{trend}")
        
        # Volatility level
        if 'atr_pct' in features:
            vol = 'HIGH' if features['atr_pct'] > 2 else 'LOW' if features['atr_pct'] < 0.5 else 'MED'
            key_parts.append(f"VOL_{vol}")
        
        # Stoch RSI
        if 'stoch_rsi_k' in features:
            stoch = 'OB' if features['stoch_rsi_k'] > 80 else 'OS' if features['stoch_rsi_k'] < 20 else 'MID'
            key_parts.append(f"STOCH_{stoch}")
        
        # Volume surge
        if 'volume_ratio' in features:
            vol_surge = 'SURGE' if features['volume_ratio'] > 2 else 'LOW' if features['volume_ratio'] < 0.5 else 'NORM'
            key_parts.append(f"VOL_{vol_surge}")
        
        return "_".join(key_parts) if key_parts else "DEFAULT"
    
    def update_pattern(self, pattern_hash: str, pnl: float, is_win: bool):
        """Pattern istatistiklerini guncelle"""
        stats = self.pattern_stats[pattern_hash]
        if is_win:
            stats['wins'] += 1
        else:
            stats['losses'] += 1
        stats['total_pnl'] += pnl
    
    def get_pattern_win_rate(self, pattern_hash: str) -> float:
        """Pattern'in win rate'i"""
        stats = self.pattern_stats[pattern_hash]
        total = stats['wins'] + stats['losses']
        if total == 0:
            return 0.5  # Bilgi yok, varsayilan
        return stats['wins'] / total
    
    def get_pattern_expected_pnl(self, pattern_hash: str) -> float:
        """Pattern'in ortalama PnL'i"""
        stats = self.pattern_stats[pattern_hash]
        total = stats['wins'] + stats['losses']
        if total == 0:
            return 0.0
        return stats['total_pnl'] / total
    
    def to_dict(self) -> Dict:
        return dict(self.pattern_stats)
    
    def from_dict(self, data: Dict):
        for pattern, stats in data.items():
            self.pattern_stats[pattern] = stats


class SlidingWindowTracker:
    """
    Sliding Window ile son N islemin performansini takip et
    Hizli adaptasyon icin kisa pencere (son 20-50 islem)
    """
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.windows = {
            'BUY': deque(maxlen=window_size),
            'SELL': deque(maxlen=window_size),
            'ALL': deque(maxlen=window_size * 2)
        }
    
    def add_trade(self, direction: str, pnl: float, is_win: bool):
        """Yeni trade ekle"""
        trade = {'pnl': pnl, 'is_win': is_win, 'ts': datetime.now().isoformat()}
        self.windows[direction].append(trade)
        self.windows['ALL'].append({**trade, 'direction': direction})
    
    def get_recent_win_rate(self, direction: str = 'ALL') -> float:
        """Son N islemin win rate'i"""
        window = self.windows[direction]
        if not window:
            return 0.5
        wins = sum(1 for t in window if t['is_win'])
        return wins / len(window)
    
    def get_recent_pnl(self, direction: str = 'ALL') -> float:
        """Son N islemin toplam PnL'i"""
        window = self.windows[direction]
        if not window:
            return 0.0
        return sum(t['pnl'] for t in window)
    
    def get_momentum(self, direction: str = 'ALL') -> float:
        """
        Momentum hesapla - son islemler kazaniyorsa pozitif, kaybediyorsa negatif
        Ustel agirlikli ortalama (son islemler daha onemli)
        """
        window = list(self.windows[direction])
        if not window:
            return 0.0
        
        # Ustel agirliklama
        weights = [math.exp(i * 0.1) for i in range(len(window))]
        total_weight = sum(weights)
        
        weighted_sum = sum(
            w * (1 if t['is_win'] else -1) 
            for w, t in zip(weights, window)
        )
        
        return weighted_sum / total_weight
    
    def get_streak(self, direction: str = 'ALL') -> int:
        """Mevcut streak (pozitif = kazanma serisi, negatif = kaybetme serisi)"""
        window = list(self.windows[direction])
        if not window:
            return 0
        
        streak = 0
        last_result = window[-1]['is_win']
        
        for trade in reversed(window):
            if trade['is_win'] == last_result:
                streak += 1 if last_result else -1
            else:
                break
        
        return streak
    
    def to_dict(self) -> Dict:
        return {k: list(v) for k, v in self.windows.items()}
    
    def from_dict(self, data: Dict):
        for direction, trades in data.items():
            self.windows[direction] = deque(trades, maxlen=self.window_size if direction != 'ALL' else self.window_size * 2)


class EnsembleDecisionMaker:
    """
    Ensemble Decision System - Birden fazla modelin oyu
    Her model farkli bir perspektiften bakar
    """
    
    def __init__(self, thompson: ThompsonSampler, hasher: FeatureHasher, tracker: SlidingWindowTracker):
        self.thompson = thompson
        self.hasher = hasher
        self.tracker = tracker
        
        # Model agirliklari (performansa gore dinamik olarak guncellenir)
        self.model_weights = {
            'thompson': 0.35,      # Thompson Sampling
            'pattern': 0.25,       # Feature Pattern
            'momentum': 0.20,      # Momentum/Streak
            'sliding': 0.20       # Sliding Window
        }
        
        # Model performanslari (self-evaluation)
        self.model_scores = defaultdict(lambda: {'correct': 0, 'total': 0})
    
    def get_decision(self, direction: str, confidence: float, features: Dict, market_regime: str) -> Dict:
        """
        Ensemble karar verme
        
        Returns: {
            'take_signal': bool,
            'adjusted_confidence': float,
            'position_size_multiplier': float,  # 0.5 - 2.0
            'reasoning': str,
            'model_votes': Dict[str, float]
        }
        """
        votes = {}
        
        # 1. Thompson Sampling Vote
        arm_id = f"{direction}_{market_regime}_{int(confidence * 10)}"
        thompson_score = self.thompson.get_expected_reward(arm_id)
        votes['thompson'] = thompson_score
        
        # 2. Pattern Match Vote
        pattern_hash = self.hasher.hash_features(features)
        pattern_win_rate = self.hasher.get_pattern_win_rate(pattern_hash)
        pattern_expected_pnl = self.hasher.get_pattern_expected_pnl(pattern_hash)
        votes['pattern'] = pattern_win_rate
        
        # 3. Momentum Vote
        momentum = self.tracker.get_momentum(direction)
        streak = self.tracker.get_streak(direction)
        momentum_score = 0.5 + (momentum * 0.3)  # -1 to 1 -> 0.2 to 0.8
        votes['momentum'] = max(0.1, min(0.9, momentum_score))
        
        # 4. Sliding Window Vote
        recent_win_rate = self.tracker.get_recent_win_rate(direction)
        votes['sliding'] = recent_win_rate
        
        # Weighted ensemble score
        ensemble_score = sum(
            self.model_weights[model] * score 
            for model, score in votes.items()
        )
        
        # === KARAR MANTIGI ===
        # ⚠️ CRITICAL FIX: ASLA SİNYAL REDDETME!
        # Düşük skorlu sinyallerde pozisyonu küçült ama işleme devam et
        # Aksi halde öğrenme döngüsü ölür.
        
        # Position size multiplier (0.3 - 2.0) - Düşük skor = küçük pozisyon
        
        # Position size multiplier (0.3 - 2.0) - Düşük skor = daha küçük pozisyon ama ASLA 0
        if ensemble_score >= 0.65:
            position_mult = 1.5 + (ensemble_score - 0.65) * 2  # Max 2.0
        elif ensemble_score >= 0.50:
            position_mult = 1.0 + (ensemble_score - 0.50) * 1  # 1.0 - 1.5
        elif ensemble_score >= 0.35:
            position_mult = 0.5 + (ensemble_score - 0.35) * 1.5  # 0.5 - 1.0
        else:
            position_mult = 0.3  # Minimum - ÇOK DÜŞÜK SKOR bile işlem alsın, makine öğrensin
        
        position_mult = max(0.3, min(2.0, position_mult))
        
        # Streak bonusu/cezasi
        if streak >= 3:
            position_mult *= 1.1  # Kazanma serisinde biraz arttir
        elif streak <= -3:
            position_mult *= 0.85  # Kaybetme serisinde azalt
        
        # Reasoning
        reasoning_parts = []
        if votes['thompson'] > 0.6:
            reasoning_parts.append(f"Thompson: GUCLÜ ({votes['thompson']:.2f})")
        if votes['pattern'] > 0.6:
            reasoning_parts.append(f"Pattern: GUCLÜ ({votes['pattern']:.2f})")
        if momentum > 0.3:
            reasoning_parts.append(f"Momentum: YUKARI ({momentum:.2f})")
        if votes['sliding'] > 0.6:
            reasoning_parts.append(f"Son islemler: IYI ({votes['sliding']:.2f})")
        
        if not reasoning_parts:
            reasoning_parts.append(f"Ensemble: NOTR ({ensemble_score:.2f})")
        
        return {
            'take_signal': True,  # Kalite kapısını geçti
            'adjusted_confidence': confidence,
            'position_size_multiplier': position_mult,
            'ensemble_score': ensemble_score,
            'reasoning': " | ".join(reasoning_parts),
            'model_votes': votes,
            'pattern_hash': pattern_hash,
            'streak': streak,
            'momentum': momentum
        }
    
    def update_model_performance(self, model_name: str, was_correct: bool):
        """Model performansini guncelle (self-evaluation)"""
        self.model_scores[model_name]['total'] += 1
        if was_correct:
            self.model_scores[model_name]['correct'] += 1
        
        # Agirliklari dinamik olarak ayarla
        total_weight = 0
        for model in self.model_weights:
            stats = self.model_scores[model]
            if stats['total'] >= 10:
                accuracy = stats['correct'] / stats['total']
                self.model_weights[model] = max(0.1, min(0.5, accuracy))
            total_weight += self.model_weights[model]
        
        # Normalize
        for model in self.model_weights:
            self.model_weights[model] /= total_weight


class UltraFastBrain:
    """
    Ana Ultra Fast Brain sinifi
    Tum bilesenleri birlestirir ve yuksek seviye API sunar
    """
    
    def __init__(self):
        self.memory = self._load_memory()
        self.config = self._load_config()
        
        # Alt bilesenler
        self.thompson = ThompsonSampler()
        self.hasher = FeatureHasher()
        self.tracker = SlidingWindowTracker(window_size=50)  # 30 → 50 (daha stabil öğrenme)
        
        # Ensemble - ONCE olustur (restore icin gerekli)
        self.ensemble = EnsembleDecisionMaker(self.thompson, self.hasher, self.tracker)
        
        # Onceki hafizayi yukle (ensemble olusturulduktan sonra)
        self._restore_components()
        
        # Stats
        self.total_decisions = 0
        self.last_decision_time = None
        
        logger.info("[ULTRA BRAIN] Ultra Fast Brain baslatildi - Hizli Karar AI Aktif")
    
    def _load_config(self) -> Dict:
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    
    def _load_memory(self) -> Dict:
        if os.path.exists(ULTRA_BRAIN_MEMORY_PATH):
            try:
                with open(ULTRA_BRAIN_MEMORY_PATH, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {}
    
    def _save_memory(self):
        try:
            self.memory['thompson'] = self.thompson.to_dict()
            self.memory['patterns'] = self.hasher.to_dict()
            self.memory['sliding'] = self.tracker.to_dict()
            self.memory['total_decisions'] = self.total_decisions
            self.memory['model_weights'] = self.ensemble.model_weights
            self.memory['last_save'] = datetime.now().isoformat()
            
            with open(ULTRA_BRAIN_MEMORY_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.memory, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Memory save error: {e}")
    
    def _restore_components(self):
        """Onceki hafizadan bilesenleri geri yukle"""
        if 'thompson' in self.memory:
            self.thompson.from_dict(self.memory['thompson'])
        if 'patterns' in self.memory:
            self.hasher.from_dict(self.memory['patterns'])
        if 'sliding' in self.memory:
            self.tracker.from_dict(self.memory['sliding'])
        if 'model_weights' in self.memory:
            self.ensemble.model_weights = self.memory['model_weights']
        self.total_decisions = self.memory.get('total_decisions', 0)
    
    # ===== ANA API =====
    
    def decide(self, signal_data: Dict) -> Dict:
        """
        Hizli karar ver - SINYAL REDDETMEZ, sadece parametreleri ayarlar
        
        Args:
            signal_data: {
                'direction': 'BUY' | 'SELL',
                'confidence': float,
                'quality_score': float,
                'features': dict,
                'market_regime': str,
                'symbol': str
            }
        
        Returns: {
            'take_signal': True (hep),
            'adjusted_confidence': float,
            'position_size_multiplier': float,
            'adjusted_tp': float (optional),
            'adjusted_sl': float (optional),
            'reasoning': str,
            'decision_id': str
        }
        """
        direction = signal_data.get('direction', 'BUY')
        confidence = signal_data.get('confidence', 0.5)
        features = signal_data.get('features', {})
        market_regime = signal_data.get('market_regime', 'SIDEWAYS')
        symbol = signal_data.get('symbol', 'UNKNOWN')
        
        # Ensemble karar al
        decision = self.ensemble.get_decision(direction, confidence, features, market_regime)
        
        # Decision ID
        decision_id = f"{symbol}_{direction}_{datetime.now().strftime('%H%M%S')}"
        decision['decision_id'] = decision_id
        
        # TP/SL ayarlama (opsiyonel)
        base_tp = self.config.get('filters', {}).get(f'TP_PCT_HIGH', 1.8)
        base_sl = self.config.get('filters', {}).get(f'SL_PCT_HIGH', 1.0)
        
        # Iyi performans = daha genis TP, kotu performans = dar SL
        if decision['ensemble_score'] > 0.6:
            decision['adjusted_tp'] = base_tp * 1.2  # Daha yuksek TP
            decision['adjusted_sl'] = base_sl  # Normal SL
        elif decision['ensemble_score'] < 0.4:
            decision['adjusted_tp'] = base_tp * 0.8  # Daha dusuk TP (erken kar al)
            decision['adjusted_sl'] = base_sl * 0.8  # Daha dar SL (erken kes)
        else:
            decision['adjusted_tp'] = base_tp
            decision['adjusted_sl'] = base_sl
        
        self.total_decisions += 1
        self.last_decision_time = datetime.now()
        
        # Log
        logger.info(f"[ULTRA] {symbol} {direction} | Score: {decision['ensemble_score']:.2f} | "
                   f"Pos: {decision['position_size_multiplier']:.2f}x | {decision['reasoning']}")
        
        return decision
    
    def learn(self, trade_result: Dict):
        """
        Islem sonucundan ogren - ANINDA GUNCELLEME (Online Learning)
        
        Args:
            trade_result: {
                'symbol': str,
                'direction': 'BUY' | 'SELL',
                'pnl': float,
                'is_win': bool,
                'confidence': float,
                'features': dict,
                'market_regime': str,
                'decision_id': str (optional)
            }
        """
        direction = trade_result.get('direction', 'BUY')
        pnl = trade_result.get('pnl', 0.0)
        is_win = trade_result.get('is_win', pnl > 0)
        confidence = trade_result.get('confidence', 0.5)
        features = trade_result.get('features', {})
        market_regime = trade_result.get('market_regime', 'SIDEWAYS')
        
        # 1. Thompson Sampling guncelle
        arm_id = f"{direction}_{market_regime}_{int(confidence * 10)}"
        self.thompson.update(arm_id, pnl)
        
        # 2. Pattern guncelle
        pattern_hash = self.hasher.hash_features(features)
        self.hasher.update_pattern(pattern_hash, pnl, is_win)
        
        # 3. Sliding window guncelle
        self.tracker.add_trade(direction, pnl, is_win)
        
        # 4. Hafizayi kaydet (her 5 islemde bir)
        if self.tracker.windows['ALL'].__len__() % 5 == 0:
            self._save_memory()
        
        logger.info(f"[ULTRA LEARN] {direction} | PnL: {pnl:+.2f}% | Pattern: {pattern_hash}")
    
    def learn_from_database(self, db_path: str = None) -> int:
        """Veritabanindan toplu ogrenme"""
        if db_path is None:
            db_path = DB_PATH
        
        learned = 0
        
        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            
            cur.execute('''
                SELECT symbol, signal_type, closed_pnl_pct, confidence, 
                       quality_score, market_regime, features, close_time
                FROM signals 
                WHERE status NOT LIKE '%OPEN%' AND closed_pnl_pct IS NOT NULL
                ORDER BY close_time ASC
            ''')
            
            rows = cur.fetchall()
            conn.close()
            
            for row in rows:
                symbol, direction, pnl, confidence, quality_score, regime, features_json, close_time = row
                
                # Features'i parse et
                try:
                    features = json.loads(features_json) if features_json else {}
                except:
                    features = {}
                
                self.learn({
                    'symbol': symbol or 'UNKNOWN',
                    'direction': direction or 'BUY',
                    'pnl': pnl or 0.0,
                    'is_win': (pnl or 0) > 0,
                    'confidence': confidence or 0.5,
                    'features': features,
                    'market_regime': regime or 'SIDEWAYS'
                })
                
                learned += 1
            
            self._save_memory()
            logger.info(f"[ULTRA] Veritabanindan {learned} islem ogrenildi")
            
            return learned
            
        except Exception as e:
            logger.error(f"Database learning error: {e}")
            return 0
    
    def get_status(self) -> str:
        """Sistem durumu ozeti"""
        buy_wr = self.tracker.get_recent_win_rate('BUY')
        sell_wr = self.tracker.get_recent_win_rate('SELL')
        momentum = self.tracker.get_momentum('ALL')
        streak = self.tracker.get_streak('ALL')
        
        patterns_count = len(self.hasher.pattern_stats)
        arms_count = len(self.thompson.arms)
        
        status = f"""
[ULTRA FAST BRAIN STATUS]
=========================
Toplam Karar: {self.total_decisions}
Ogrenilen Pattern: {patterns_count}
Thompson Arms: {arms_count}

Son 30 Islem:
  BUY Win Rate: {buy_wr:.1%}
  SELL Win Rate: {sell_wr:.1%}
  Momentum: {momentum:+.2f}
  Streak: {streak:+d}

Model Agirliklari:
  Thompson: {self.ensemble.model_weights['thompson']:.2f}
  Pattern: {self.ensemble.model_weights['pattern']:.2f}
  Momentum: {self.ensemble.model_weights['momentum']:.2f}
  Sliding: {self.ensemble.model_weights['sliding']:.2f}
"""
        return status
    
    def reset(self):
        """Hafizayi sifirla"""
        self.thompson = ThompsonSampler()
        self.hasher = FeatureHasher()
        self.tracker = SlidingWindowTracker()
        self.ensemble = EnsembleDecisionMaker(self.thompson, self.hasher, self.tracker)
        self.total_decisions = 0
        self.memory = {}
        self._save_memory()
        logger.info("[ULTRA] Hafiza sifirlandi")


# Singleton
_ultra_brain_instance = None

def get_ultra_brain() -> UltraFastBrain:
    """Singleton Ultra Fast Brain instance"""
    global _ultra_brain_instance
    if _ultra_brain_instance is None:
        _ultra_brain_instance = UltraFastBrain()
    return _ultra_brain_instance


# Test
if __name__ == "__main__":
    brain = UltraFastBrain()
    
    # Veritabanindan ogren
    brain.learn_from_database()
    
    # Test karar
    test_signal = {
        'direction': 'BUY',
        'confidence': 0.65,
        'features': {'rsi_14': 45, 'trend_strength': 0.5, 'atr_pct': 1.2, 'stoch_rsi_k': 35},
        'market_regime': 'BULL',
        'symbol': 'BTCUSDT'
    }
    
    decision = brain.decide(test_signal)
    print(f"Decision: {decision}")
    print(brain.get_status())
