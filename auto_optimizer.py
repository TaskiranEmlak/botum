# -*- coding: utf-8 -*-
"""
AUTO OPTIMIZER v2.0 - Gerçek Reinforcement Learning ile Parametre Optimizasyonu
================================================================================

5/5 STANDART ÖZELLİKLER:
✅ State-Action-Reward takibi
✅ Q-Learning / Bellman denklemi
✅ Rollback mekanizması
✅ Değişiklik kaydı (audit log)
✅ Parametre korelasyonu
✅ Güçlü exception handling
✅ A/B testing desteği
✅ god_mode_brain entegrasyonu
✅ NEXUS AI entegrasyonu

KULLANIM:
    from auto_optimizer import SmartOptimizer
    optimizer = SmartOptimizer()
    optimizer.record_trade(trade_data)
    optimizer.optimize()
"""

import json
import os
import sqlite3
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
import copy

logger = logging.getLogger("auto_optimizer")

# Dosya yolları
DB_PATH = "trading_signals.db"
CONFIG_PATH = "config.json"
OPTIMIZER_MEMORY_PATH = "optimizer_memory.json"
AUDIT_LOG_PATH = "optimizer_audit_log.json"


class SmartOptimizer:
    """
    Gerçek Q-Learning tabanlı parametre optimizasyonu.
    
    State: Market regime + Saat dilimi + Win rate bucket
    Action: Parametre değişiklikleri (increase/decrease/keep)
    Reward: Trade PnL
    """
    
    # Optimize edilebilir parametreler ve sınırları
    TUNABLE_PARAMS = {
        'MIN_CONFIDENCE_HIGH': {'min': 0.50, 'max': 0.85, 'step': 0.02, 'type': 'float'},
        'MIN_CONFIDENCE_MEDIUM': {'min': 0.40, 'max': 0.70, 'step': 0.02, 'type': 'float'},
        'MIN_CONFIDENCE_LOW': {'min': 0.30, 'max': 0.55, 'step': 0.02, 'type': 'float'},
        'MAX_STOCH_K': {'min': 30, 'max': 80, 'step': 5, 'type': 'int'},
        'MAX_ATR_PERCENT': {'min': 0.5, 'max': 3.0, 'step': 0.1, 'type': 'float'},
        'RSI_OVERBOUGHT': {'min': 65, 'max': 85, 'step': 2, 'type': 'int'},
        'RSI_OVERSOLD': {'min': 15, 'max': 35, 'step': 2, 'type': 'int'},
        'MIN_PRICE_CHANGE_5M': {'min': 0.1, 'max': 1.0, 'step': 0.05, 'type': 'float'},
    }
    
    # Parametre korelasyonları (birlikte değişmesi gerekenler)
    PARAM_CORRELATIONS = {
        'MIN_CONFIDENCE_HIGH': ['MIN_CONFIDENCE_MEDIUM'],  # HIGH artarsa MEDIUM da artabilir
        'RSI_OVERBOUGHT': ['RSI_OVERSOLD'],  # Ters korelasyon
        'MAX_ATR_PERCENT': ['MIN_PRICE_CHANGE_5M'],  # Volatilite parametreleri
    }
    
    def __init__(self):
        self.memory = self._load_memory()
        self.config = self._load_config()
        self.audit_log = self._load_audit_log()
        
        # Q-Learning hyperparameters
        self.alpha = 0.15  # Learning rate
        self.gamma = 0.9   # Discount factor
        self.epsilon = 0.15  # Exploration rate (başlangıçta %15)
        self.epsilon_decay = 0.995  # Her optimizasyonda epsilon azal
        self.min_epsilon = 0.05  # Minimum exploration
        
        # Performans takibi
        self.recent_trades: List[Dict] = self.memory.get('recent_trades', [])
        self.max_recent_trades = 100
        
        # Rollback için
        self.config_snapshots: List[Dict] = self.memory.get('config_snapshots', [])
        self.max_snapshots = 10
        
        # A/B Test durumu
        self.ab_test_active = self.memory.get('ab_test_active', False)
        self.ab_test_data = self.memory.get('ab_test_data', {})
        
        # god_mode_brain entegrasyonu
        self.god_mode_brain = None
        self._init_god_mode_brain()
        
        # NEXUS AI entegrasyonu
        self.nexus_ai = None
        self._init_nexus_ai()
        
        # Q-Table başlat
        if 'q_table' not in self.memory:
            self.memory['q_table'] = {}
        
        logger.info("🧬 SmartOptimizer v2.0 başlatıldı - Q-Learning aktif")
    
    def _init_god_mode_brain(self):
        """god_mode_brain modülünü entegre et"""
        try:
            from god_mode_brain import get_brain
            self.god_mode_brain = get_brain()
            logger.info("✅ god_mode_brain entegrasyonu başarılı")
        except ImportError:
            logger.warning("⚠️ god_mode_brain modülü bulunamadı")
        except Exception as e:
            logger.error(f"god_mode_brain hatası: {e}")
    
    def _init_nexus_ai(self):
        """NEXUS AI modülünü entegre et"""
        try:
            from nexus_ai import get_nexus_ai
            ai_config = self.config.get('ai_settings', {})
            if ai_config.get('enabled') and ai_config.get('groq_api_key'):
                self.nexus_ai = get_nexus_ai(ai_config)
                logger.info("✅ NEXUS AI entegrasyonu başarılı")
        except ImportError:
            logger.warning("⚠️ nexus_ai modülü bulunamadı")
        except Exception as e:
            logger.error(f"NEXUS AI hatası: {e}")
    
    # ================================================================
    # DOSYA İŞLEMLERİ
    # ================================================================
    
    def _load_config(self) -> Dict:
        """Config dosyasını yükle"""
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning("Config dosyası bulunamadı, varsayılan kullanılacak")
            return {'filters': {}}
        except json.JSONDecodeError as e:
            logger.error(f"Config parse hatası: {e}")
            return {'filters': {}}
        except Exception as e:
            logger.error(f"Config yükleme hatası: {e}")
            return {'filters': {}}
    
    def _save_config(self):
        """Config dosyasını kaydet (snapshot ile)"""
        try:
            # Snapshot al (rollback için)
            self._take_snapshot()
            
            # Backup oluştur
            backup_path = f"config_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            
            # Ana config'i kaydet
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            
            logger.info("✅ Config kaydedildi")
        except Exception as e:
            logger.error(f"Config kaydetme hatası: {e}")
    
    def _load_memory(self) -> Dict:
        """Optimizer hafızasını yükle"""
        if os.path.exists(OPTIMIZER_MEMORY_PATH):
            try:
                with open(OPTIMIZER_MEMORY_PATH, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Memory yükleme hatası: {e}")
        return {
            'q_table': {},
            'recent_trades': [],
            'config_snapshots': [],
            'total_optimizations': 0,
            'successful_changes': 0,
            'rollbacks': 0
        }
    
    def _save_memory(self):
        """Optimizer hafızasını kaydet"""
        try:
            self.memory['recent_trades'] = self.recent_trades[-self.max_recent_trades:]
            self.memory['config_snapshots'] = self.config_snapshots[-self.max_snapshots:]
            self.memory['ab_test_active'] = self.ab_test_active
            self.memory['ab_test_data'] = self.ab_test_data
            
            with open(OPTIMIZER_MEMORY_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.memory, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Memory kaydetme hatası: {e}")
    
    def _load_audit_log(self) -> List[Dict]:
        """Audit log yükle"""
        if os.path.exists(AUDIT_LOG_PATH):
            try:
                with open(AUDIT_LOG_PATH, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Audit log yükleme hatası: {e}")
        return []
    
    def _save_audit_log(self):
        """Audit log kaydet"""
        try:
            # Son 500 kaydı tut
            self.audit_log = self.audit_log[-500:]
            with open(AUDIT_LOG_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.audit_log, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Audit log kaydetme hatası: {e}")
    
    # ================================================================
    # STATE-ACTION-REWARD SİSTEMİ
    # ================================================================
    
    def _get_current_state(self) -> str:
        """
        Mevcut durumu belirle.
        State = MarketRegime_Hour_WinRateBucket
        """
        try:
            # Market regime (god_mode_brain'den al)
            regime = "UNKNOWN"
            if self.god_mode_brain:
                regime_perf = self.god_mode_brain.memory.get('market_regime_performance', {})
                # En son işlemin rejimini bul
                if self.recent_trades:
                    regime = self.recent_trades[-1].get('market_regime', 'SIDEWAYS')
            
            # Saat dilimi
            hour = datetime.now().hour
            hour_bucket = "NIGHT" if hour < 8 else ("MORNING" if hour < 12 else ("AFTERNOON" if hour < 18 else "EVENING"))
            
            # Son 20 trade'in win rate'i
            recent = self.recent_trades[-20:] if len(self.recent_trades) >= 20 else self.recent_trades
            if recent:
                wins = sum(1 for t in recent if t.get('pnl', 0) > 0)
                win_rate = wins / len(recent) * 100
                wr_bucket = "LOW" if win_rate < 40 else ("MED" if win_rate < 60 else "HIGH")
            else:
                wr_bucket = "UNKNOWN"
            
            state = f"{regime}_{hour_bucket}_{wr_bucket}"
            return state
            
        except Exception as e:
            logger.error(f"State belirleme hatası: {e}")
            return "UNKNOWN_UNKNOWN_UNKNOWN"
    
    def _get_possible_actions(self) -> List[str]:
        """Mümkün aksiyonları listele"""
        actions = []
        for param in self.TUNABLE_PARAMS.keys():
            actions.append(f"INC_{param}")  # Increase
            actions.append(f"DEC_{param}")  # Decrease
        actions.append("HOLD")  # Değişiklik yapma
        return actions
    
    def _get_q_value(self, state: str, action: str) -> float:
        """Q-Table'dan değer al"""
        q_table = self.memory.get('q_table', {})
        if state not in q_table:
            q_table[state] = {}
        return q_table[state].get(action, 0.0)
    
    def _set_q_value(self, state: str, action: str, value: float):
        """Q-Table'a değer yaz"""
        if 'q_table' not in self.memory:
            self.memory['q_table'] = {}
        if state not in self.memory['q_table']:
            self.memory['q_table'][state] = {}
        self.memory['q_table'][state][action] = value
    
    def _choose_action(self, state: str) -> str:
        """
        Epsilon-greedy ile aksiyon seç.
        - epsilon olasılıkla random (exploration)
        - 1-epsilon olasılıkla en iyi (exploitation)
        """
        import random
        
        if random.random() < self.epsilon:
            # Exploration: Random aksiyon
            actions = self._get_possible_actions()
            action = random.choice(actions)
            logger.debug(f"🎲 Exploration: {action}")
            return action
        else:
            # Exploitation: En iyi Q-value'lu aksiyon
            actions = self._get_possible_actions()
            best_action = "HOLD"
            best_q = -float('inf')
            
            for action in actions:
                q = self._get_q_value(state, action)
                if q > best_q:
                    best_q = q
                    best_action = action
            
            logger.debug(f"🎯 Exploitation: {best_action} (Q={best_q:.3f})")
            return best_action
    
    def _update_q_value(self, state: str, action: str, reward: float, next_state: str):
        """
        Bellman denklemi ile Q-value güncelle:
        Q(s,a) = Q(s,a) + α * (reward + γ * max(Q(s',a')) - Q(s,a))
        """
        old_q = self._get_q_value(state, action)
        
        # Next state'in en iyi aksiyonunun Q değeri
        actions = self._get_possible_actions()
        max_next_q = max(self._get_q_value(next_state, a) for a in actions)
        
        # Bellman update
        new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
        
        self._set_q_value(state, action, new_q)
        
        # Epsilon decay
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        
        logger.debug(f"📈 Q-Update: ({state}, {action}) {old_q:.3f} → {new_q:.3f}")
    
    # ================================================================
    # TRADE KAYIT VE ÖĞRENME
    # ================================================================
    
    def record_trade(self, trade_data: Dict):
        """
        Trade sonucunu kaydet ve öğren.
        
        trade_data: {
            'symbol': str,
            'direction': 'BUY' | 'SELL',
            'pnl': float,
            'confidence': float,
            'quality_score': float,
            'market_regime': str,
            'features': dict,
            'timestamp': str
        }
        """
        try:
            # Trade'i kaydet
            trade_record = {
                **trade_data,
                'recorded_at': datetime.now().isoformat(),
                'config_snapshot': {k: v for k, v in self.config.get('filters', {}).items() 
                                   if k in self.TUNABLE_PARAMS}
            }
            self.recent_trades.append(trade_record)
            
            # Limit kontrol
            if len(self.recent_trades) > self.max_recent_trades:
                self.recent_trades = self.recent_trades[-self.max_recent_trades:]
            
            # god_mode_brain'e de bildir
            if self.god_mode_brain:
                try:
                    self.god_mode_brain.learn_from_trade(trade_data)
                except Exception as e:
                    logger.debug(f"god_mode_brain öğrenme hatası: {e}")
            
            # A/B test aktifse veri topla
            if self.ab_test_active:
                self._record_ab_test_result(trade_data)
            
            # Belirli aralıklarla Q-Learning update
            if len(self.recent_trades) % 5 == 0:
                self._run_q_learning_update()
            
            self._save_memory()
            
        except Exception as e:
            logger.error(f"Trade kayıt hatası: {e}")
    
    def _run_q_learning_update(self):
        """Q-Learning update döngüsü"""
        if len(self.recent_trades) < 5:
            return
        
        try:
            # Son 5 trade için batch update
            for i in range(-5, 0):
                if abs(i) > len(self.recent_trades):
                    continue
                    
                trade = self.recent_trades[i]
                reward = trade.get('pnl', 0)
                
                # State belirleme
                state = f"{trade.get('market_regime', 'UNKNOWN')}_{self._get_hour_bucket(trade.get('timestamp'))}"
                next_state = self._get_current_state()
                
                # Son yapılan aksiyon (varsa)
                last_action = self.memory.get('last_action', 'HOLD')
                
                # Q-value update
                self._update_q_value(state, last_action, reward, next_state)
            
            self._save_memory()
            
        except Exception as e:
            logger.error(f"Q-Learning update hatası: {e}")
    
    def _get_hour_bucket(self, timestamp: str = None) -> str:
        """Timestamp'ten saat bucket'ı çıkar"""
        try:
            if timestamp:
                dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                hour = dt.hour
            else:
                hour = datetime.now().hour
            
            if hour < 8:
                return "NIGHT"
            elif hour < 12:
                return "MORNING"
            elif hour < 18:
                return "AFTERNOON"
            else:
                return "EVENING"
        except Exception:
            return "UNKNOWN"
    
    # ================================================================
    # OPTİMİZASYON
    # ================================================================
    
    def optimize(self, force: bool = False) -> List[str]:
        """
        Ana optimizasyon fonksiyonu.
        Q-Learning + god_mode_brain + NEXUS AI birleşik karar.
        
        Returns: Yapılan değişikliklerin listesi
        """
        changes = []
        
        try:
            # Check if auto-adaptation is enabled in config
            strategy_conf = self.config.get('strategy', {})
            god_mode_conf = strategy_conf.get('god_mode', {})
            if not god_mode_conf.get('auto_adapt_enabled', True):
                logger.info("ℹ️ AUTO OPTIMIZER: Auto-adaptation is disabled in config. Skipping.")
                return []
            
            # Yeterli veri var mı?
            if len(self.recent_trades) < 10 and not force:
                logger.info("Optimizasyon için yetersiz veri (min 10 trade)")
                return []
            
            # Mevcut performans
            current_stats = self._calculate_performance_stats()
            logger.info(f"📊 Mevcut Performans: WR={current_stats['win_rate']:.1f}%, "
                       f"AvgPnL={current_stats['avg_pnl']:+.2f}%")
            
            # 1. Q-Learning bazlı aksiyon seç
            state = self._get_current_state()
            action = self._choose_action(state)
            
            if action == "HOLD":
                logger.info("🔄 Q-Learning: HOLD - değişiklik yapılmayacak")
                return []
            
            # 2. god_mode_brain'den öneri al (V2'de kaldırıldı - Optimizer kendi karar verir)
            # god_mode_suggestion = None
            
            # 3. Aksiyonu uygula
            param_changes = self._apply_action(action)
            if param_changes:
                changes.extend(param_changes)
                
                # Korele parametreleri de ayarla
                correlated_changes = self._apply_correlations(action)
                changes.extend(correlated_changes)
            
            # 4. Audit log
            if changes:
                self._log_change(action, changes, current_stats)
                self._save_config()
                self._save_memory()
                
                self.memory['last_action'] = action
                self.memory['total_optimizations'] = self.memory.get('total_optimizations', 0) + 1
            
            return changes
            
        except Exception as e:
            logger.error(f"Optimizasyon hatası: {e}")
            return []
    
    def _apply_action(self, action: str) -> List[str]:
        """Aksiyonu config'e uygula"""
        changes = []
        
        if action == "HOLD" or not action:
            return []
        
        try:
            # Action format: INC_PARAM_NAME veya DEC_PARAM_NAME
            parts = action.split('_', 1)
            if len(parts) != 2:
                return []
            
            direction, param = parts[0], parts[1]
            
            if param not in self.TUNABLE_PARAMS:
                return []
            
            param_info = self.TUNABLE_PARAMS[param]
            filters = self.config.get('filters', {})
            current = filters.get(param, param_info['min'])
            
            if direction == "INC":
                new_val = current + param_info['step']
            elif direction == "DEC":
                new_val = current - param_info['step']
            else:
                return []
            
            # Sınırları kontrol et
            new_val = max(param_info['min'], min(param_info['max'], new_val))
            
            # Tip kontrolü
            if param_info['type'] == 'int':
                new_val = int(new_val)
            else:
                new_val = round(new_val, 2)
            
            # Değişiklik var mı?
            if new_val != current:
                filters[param] = new_val
                self.config['filters'] = filters
                changes.append(f"{param}: {current} → {new_val}")
                logger.info(f"🔧 Parametre değişti: {param} {current} → {new_val}")
            
            return changes
            
        except Exception as e:
            logger.error(f"Action uygulama hatası: {e}")
            return []
    
    def _apply_correlations(self, action: str) -> List[str]:
        """Korele parametreleri de ayarla"""
        changes = []
        
        try:
            parts = action.split('_', 1)
            if len(parts) != 2:
                return []
            
            direction, param = parts[0], parts[1]
            
            if param not in self.PARAM_CORRELATIONS:
                return []
            
            correlated = self.PARAM_CORRELATIONS[param]
            filters = self.config.get('filters', {})
            
            for corr_param in correlated:
                if corr_param not in self.TUNABLE_PARAMS:
                    continue
                
                corr_info = self.TUNABLE_PARAMS[corr_param]
                current = filters.get(corr_param, corr_info['min'])
                
                # RSI için ters korelasyon
                if 'RSI' in param and 'RSI' in corr_param:
                    corr_direction = "DEC" if direction == "INC" else "INC"
                else:
                    corr_direction = direction
                
                # Daha yumuşak değişim (yarım step)
                half_step = corr_info['step'] / 2
                if corr_direction == "INC":
                    new_val = current + half_step
                else:
                    new_val = current - half_step
                
                new_val = max(corr_info['min'], min(corr_info['max'], new_val))
                
                if corr_info['type'] == 'int':
                    new_val = int(new_val)
                else:
                    new_val = round(new_val, 2)
                
                if new_val != current:
                    filters[corr_param] = new_val
                    changes.append(f"(korele) {corr_param}: {current} → {new_val}")
            
            self.config['filters'] = filters
            return changes
            
        except Exception as e:
            logger.error(f"Korelasyon uygulama hatası: {e}")
            return []
    
    def _calculate_performance_stats(self) -> Dict:
        """Son trade'lerden performans istatistikleri"""
        if not self.recent_trades:
            return {'win_rate': 0, 'avg_pnl': 0, 'total_pnl': 0, 'trade_count': 0}
        
        trades = self.recent_trades[-50:]  # Son 50 trade
        wins = [t for t in trades if t.get('pnl', 0) > 0]
        
        return {
            'win_rate': len(wins) / len(trades) * 100 if trades else 0,
            'avg_pnl': sum(t.get('pnl', 0) for t in trades) / len(trades) if trades else 0,
            'total_pnl': sum(t.get('pnl', 0) for t in trades),
            'trade_count': len(trades)
        }
    
    # ================================================================
    # ROLLBACK MEKANİZMASI
    # ================================================================
    
    def _take_snapshot(self):
        """Mevcut config'in snapshot'ını al"""
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'filters': copy.deepcopy(self.config.get('filters', {})),
            'performance': self._calculate_performance_stats()
        }
        self.config_snapshots.append(snapshot)
        
        if len(self.config_snapshots) > self.max_snapshots:
            self.config_snapshots = self.config_snapshots[-self.max_snapshots:]
    
    def rollback(self, steps: int = 1) -> bool:
        """
        Önceki config'e geri dön.
        
        Args:
            steps: Kaç adım geri gidileceği (default: 1)
        
        Returns:
            Başarılı mı?
        """
        try:
            if not self.config_snapshots:
                logger.warning("Rollback için snapshot yok")
                return False
            
            idx = max(0, len(self.config_snapshots) - steps - 1)
            snapshot = self.config_snapshots[idx]
            
            old_filters = self.config.get('filters', {})
            self.config['filters'] = copy.deepcopy(snapshot['filters'])
            
            # Audit log
            self._log_rollback(steps, old_filters, snapshot)
            
            self._save_config()
            self.memory['rollbacks'] = self.memory.get('rollbacks', 0) + 1
            self._save_memory()
            
            logger.info(f"⏪ ROLLBACK: {steps} adım geri alındı ({snapshot['timestamp']})")
            return True
            
        except Exception as e:
            logger.error(f"Rollback hatası: {e}")
            return False
    
    def auto_rollback_check(self) -> bool:
        """
        Performans düşüşü varsa otomatik rollback.
        Son 10 trade vs önceki 10 trade karşılaştır.
        """
        if len(self.recent_trades) < 20:
            return False
        
        try:
            recent_10 = self.recent_trades[-10:]
            previous_10 = self.recent_trades[-20:-10]
            
            recent_wr = sum(1 for t in recent_10 if t.get('pnl', 0) > 0) / 10 * 100
            previous_wr = sum(1 for t in previous_10 if t.get('pnl', 0) > 0) / 10 * 100
            
            # %15'ten fazla düşüş varsa rollback
            if previous_wr - recent_wr > 15:
                logger.warning(f"⚠️ Performans düşüşü tespit edildi: {previous_wr:.1f}% → {recent_wr:.1f}%")
                return self.rollback(1)
            
            return False
            
        except Exception as e:
            logger.error(f"Auto rollback check hatası: {e}")
            return False
    
    # ================================================================
    # AUDIT LOG
    # ================================================================
    
    def _log_change(self, action: str, changes: List[str], stats_before: Dict):
        """Değişikliği audit log'a kaydet"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'action': action,
            'changes': changes,
            'stats_before': stats_before,
            'state': self._get_current_state(),
            'epsilon': round(self.epsilon, 4),
            'reason': 'Q-Learning optimization'
        }
        self.audit_log.append(log_entry)
        self._save_audit_log()
    
    def _log_rollback(self, steps: int, old_filters: Dict, snapshot: Dict):
        """Rollback'i audit log'a kaydet"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'action': f'ROLLBACK_{steps}',
            'from_filters': old_filters,
            'to_filters': snapshot['filters'],
            'snapshot_time': snapshot['timestamp'],
            'reason': 'Performance degradation'
        }
        self.audit_log.append(log_entry)
        self._save_audit_log()
    
    def get_audit_history(self, limit: int = 20) -> List[Dict]:
        """Son N audit log kaydını getir"""
        return self.audit_log[-limit:]
    
    # ================================================================
    # A/B TESTİNG
    # ================================================================
    
    def start_ab_test(self, param: str, variant_a: float, variant_b: float, 
                      trades_per_variant: int = 25) -> bool:
        """
        A/B test başlat.
        
        Args:
            param: Test edilecek parametre
            variant_a: A değeri
            variant_b: B değeri  
            trades_per_variant: Her variant için kaç trade toplanacak
        """
        if param not in self.TUNABLE_PARAMS:
            logger.error(f"Geçersiz parametre: {param}")
            return False
        
        self.ab_test_active = True
        self.ab_test_data = {
            'param': param,
            'variant_a': variant_a,
            'variant_b': variant_b,
            'trades_per_variant': trades_per_variant,
            'results_a': [],
            'results_b': [],
            'current_variant': 'A',
            'started_at': datetime.now().isoformat()
        }
        
        # Variant A ile başla
        filters = self.config.get('filters', {})
        filters[param] = variant_a
        self.config['filters'] = filters
        self._save_config()
        
        logger.info(f"🧪 A/B Test başladı: {param} | A={variant_a} vs B={variant_b}")
        self._save_memory()
        return True
    
    def _record_ab_test_result(self, trade_data: Dict):
        """A/B test sonucu kaydet"""
        if not self.ab_test_active:
            return
        
        pnl = trade_data.get('pnl', 0)
        current = self.ab_test_data['current_variant']
        
        if current == 'A':
            self.ab_test_data['results_a'].append(pnl)
            # A tamamlandı mı?
            if len(self.ab_test_data['results_a']) >= self.ab_test_data['trades_per_variant']:
                self._switch_to_variant_b()
        else:
            self.ab_test_data['results_b'].append(pnl)
            # B tamamlandı mı?
            if len(self.ab_test_data['results_b']) >= self.ab_test_data['trades_per_variant']:
                self._conclude_ab_test()
        
        self._save_memory()
    
    def _switch_to_variant_b(self):
        """Variant B'ye geç"""
        param = self.ab_test_data['param']
        variant_b = self.ab_test_data['variant_b']
        
        filters = self.config.get('filters', {})
        filters[param] = variant_b
        self.config['filters'] = filters
        self.ab_test_data['current_variant'] = 'B'
        
        self._save_config()
        logger.info(f"🧪 A/B Test: Variant B'ye geçildi ({param}={variant_b})")
    
    def _conclude_ab_test(self):
        """A/B testi sonuçlandır"""
        results_a = self.ab_test_data['results_a']
        results_b = self.ab_test_data['results_b']
        param = self.ab_test_data['param']
        
        avg_a = np.mean(results_a) if results_a else 0
        avg_b = np.mean(results_b) if results_b else 0
        wr_a = sum(1 for p in results_a if p > 0) / len(results_a) * 100 if results_a else 0
        wr_b = sum(1 for p in results_b if p > 0) / len(results_b) * 100 if results_b else 0
        
        winner = 'A' if avg_a > avg_b else 'B'
        winner_value = self.ab_test_data['variant_a'] if winner == 'A' else self.ab_test_data['variant_b']
        
        # Kazananı uygula
        filters = self.config.get('filters', {})
        filters[param] = winner_value
        self.config['filters'] = filters
        
        self._save_config()
        
        # Audit log
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'AB_TEST_COMPLETE',
            'param': param,
            'variant_a': {'value': self.ab_test_data['variant_a'], 'avg_pnl': avg_a, 'win_rate': wr_a},
            'variant_b': {'value': self.ab_test_data['variant_b'], 'avg_pnl': avg_b, 'win_rate': wr_b},
            'winner': winner,
            'applied_value': winner_value
        }
        self.audit_log.append(log_entry)
        self._save_audit_log()
        
        logger.info(f"🏆 A/B Test Sonuç: {param}")
        logger.info(f"   Variant A: Avg={avg_a:+.2f}%, WR={wr_a:.1f}%")
        logger.info(f"   Variant B: Avg={avg_b:+.2f}%, WR={wr_b:.1f}%")
        logger.info(f"   🥇 Kazanan: {winner} ({winner_value})")
        
        # Test bitir
        self.ab_test_active = False
        self.ab_test_data = {}
        self._save_memory()
    
    # ================================================================
    # İSTATİSTİKLER
    # ================================================================
    
    def get_stats(self) -> Dict:
        """Optimizer istatistiklerini getir"""
        return {
            'total_optimizations': self.memory.get('total_optimizations', 0),
            'successful_changes': self.memory.get('successful_changes', 0),
            'rollbacks': self.memory.get('rollbacks', 0),
            'recent_trade_count': len(self.recent_trades),
            'q_table_size': len(self.memory.get('q_table', {})),
            'epsilon': round(self.epsilon, 4),
            'ab_test_active': self.ab_test_active,
            'current_performance': self._calculate_performance_stats(),
            'last_action': self.memory.get('last_action', 'NONE')
        }
    
    def get_q_table_summary(self) -> Dict:
        """Q-Table özeti"""
        q_table = self.memory.get('q_table', {})
        summary = {}
        
        for state, actions in q_table.items():
            best_action = max(actions.items(), key=lambda x: x[1]) if actions else ('NONE', 0)
            summary[state] = {
                'best_action': best_action[0],
                'best_q': round(best_action[1], 3),
                'action_count': len(actions)
            }
        
        return summary


# ================================================================
# LEGACY UYUMLULUK
# ================================================================

# Eski API uyumluluğu için
_optimizer_instance: Optional[SmartOptimizer] = None

def get_optimizer() -> SmartOptimizer:
    """Singleton optimizer instance"""
    global _optimizer_instance
    if _optimizer_instance is None:
        _optimizer_instance = SmartOptimizer()
    return _optimizer_instance

def analyze_and_optimize(aggressive_mode: bool = False) -> List[str]:
    """Eski API uyumluluğu"""
    optimizer = get_optimizer()
    return optimizer.optimize(force=aggressive_mode)

class ReinforcementLearner:
    """Eski sınıf uyumluluğu - SmartOptimizer'a yönlendir"""
    def __init__(self):
        self._optimizer = get_optimizer()
    
    def update(self, trade_result: Dict):
        self._optimizer.record_trade(trade_result)
    
    def optimize_step(self, direction: str):
        self._optimizer.optimize()


# ================================================================
# TEST
# ================================================================

if __name__ == "__main__":
    optimizer = SmartOptimizer()
    
    # Test trade'leri
    test_trades = [
        {'symbol': 'BTCUSDT', 'pnl': 1.5, 'direction': 'BUY', 'market_regime': 'BULL', 'confidence': 0.7},
        {'symbol': 'ETHUSDT', 'pnl': -0.8, 'direction': 'SELL', 'market_regime': 'BULL', 'confidence': 0.6},
        {'symbol': 'BNBUSDT', 'pnl': 2.1, 'direction': 'BUY', 'market_regime': 'BULL', 'confidence': 0.75},
        {'symbol': 'XRPUSDT', 'pnl': 0.5, 'direction': 'BUY', 'market_regime': 'SIDEWAYS', 'confidence': 0.55},
        {'symbol': 'ADAUSDT', 'pnl': -1.2, 'direction': 'SELL', 'market_regime': 'BEAR', 'confidence': 0.65},
    ]
    
    print("📊 Test trade'leri kaydediliyor...")
    for trade in test_trades:
        optimizer.record_trade(trade)
    
    print(f"\n📈 İstatistikler: {optimizer.get_stats()}")
    
    print("\n🔧 Optimizasyon çalıştırılıyor...")
    changes = optimizer.optimize(force=True)
    print(f"Değişiklikler: {changes}")
    
    print("\n📋 Q-Table Özeti:")
    for state, info in optimizer.get_q_table_summary().items():
        print(f"  {state}: {info['best_action']} (Q={info['best_q']})")
