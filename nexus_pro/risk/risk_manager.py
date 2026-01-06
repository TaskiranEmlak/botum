# ============================================================
# NEXUS PRO - Risk Manager
# ============================================================
# Pozisyon boyutlandırma, SL/TP, Drawdown koruma
# ============================================================

import logging
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date
import json
import os

logger = logging.getLogger("nexus_pro.risk")

@dataclass
class Position:
    """Açık pozisyon"""
    symbol: str
    direction: str  # "LONG" veya "SHORT"
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    pnl: float = 0.0

@dataclass
class DailyStats:
    """Günlük istatistikler"""
    date: str
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    current_drawdown: float = 0.0

class RiskManager:
    """
    Risk Yönetimi
    
    Özellikler:
    - Dinamik pozisyon boyutlandırma
    - ATR bazlı SL/TP
    - Günlük drawdown limiti
    - Max açık pozisyon limiti
    """
    
    def __init__(
        self,
        max_position_size: float = 0.02,
        max_open_positions: int = 5,
        max_daily_drawdown: float = 0.10,
        default_sl_percent: float = 1.0,
        default_tp_percent: float = 2.0
    ):
        self.max_position_size = max_position_size
        self.max_open_positions = max_open_positions
        self.max_daily_drawdown = max_daily_drawdown
        self.default_sl_percent = default_sl_percent
        self.default_tp_percent = default_tp_percent
        
        self.open_positions: Dict[str, Position] = {}
        self.daily_stats = DailyStats(date=str(date.today()))
        self.is_paused = False
        
        self._load_state()
        
    def can_open_position(self, symbol: str) -> Tuple[bool, str]:
        """Yeni pozisyon açılabilir mi?"""
        # Pause kontrolü
        if self.is_paused:
            return False, "Trading paused due to drawdown limit"
            
        # Max pozisyon kontrolü
        if len(self.open_positions) >= self.max_open_positions:
            return False, f"Max open positions reached ({self.max_open_positions})"
            
        # Aynı sembolde açık pozisyon var mı?
        if symbol in self.open_positions:
            return False, f"Already have open position in {symbol}"
            
        # Drawdown kontrolü
        if self.daily_stats.current_drawdown >= self.max_daily_drawdown:
            self.is_paused = True
            return False, f"Daily drawdown limit reached ({self.max_daily_drawdown*100:.1f}%)"
            
        return True, "OK"
        
    def calculate_position_size(
        self,
        account_balance: float,
        entry_price: float,
        stop_loss: float,
        confidence: float = 0.7
    ) -> float:
        """
        Kelly Criterion benzeri pozisyon boyutu hesapla
        
        Args:
            account_balance: Hesap bakiyesi
            entry_price: Giriş fiyatı
            stop_loss: Stop loss fiyatı
            confidence: Sinyal güveni (0-1)
            
        Returns:
            Pozisyon boyutu (quantity)
        """
        # Risk miktarı (balance * max_position_size)
        max_risk = account_balance * self.max_position_size
        
        # Confidence'a göre ayarla (düşük güven = düşük risk)
        adjusted_risk = max_risk * confidence
        
        # SL mesafesi
        sl_distance = abs(entry_price - stop_loss)
        if sl_distance == 0:
            sl_distance = entry_price * (self.default_sl_percent / 100)
            
        # Pozisyon boyutu = Risk / SL mesafesi
        quantity = adjusted_risk / sl_distance
        
        return quantity
        
    def calculate_sl_tp(
        self,
        entry_price: float,
        direction: str,
        atr: Optional[float] = None,
        atr_multiplier: float = 1.5
    ) -> Tuple[float, float]:
        """
        SL ve TP hesapla
        
        Args:
            entry_price: Giriş fiyatı
            direction: "LONG" veya "SHORT"
            atr: ATR değeri (opsiyonel)
            atr_multiplier: ATR çarpanı
            
        Returns:
            (stop_loss, take_profit)
        """
        if atr and atr > 0:
            # ATR bazlı
            sl_distance = atr * atr_multiplier
            tp_distance = atr * atr_multiplier * 2  # 2:1 R/R
        else:
            # Yüzde bazlı
            sl_distance = entry_price * (self.default_sl_percent / 100)
            tp_distance = entry_price * (self.default_tp_percent / 100)
            
        if direction == "LONG":
            stop_loss = entry_price - sl_distance
            take_profit = entry_price + tp_distance
        else:
            stop_loss = entry_price + sl_distance
            take_profit = entry_price - tp_distance
            
        return stop_loss, take_profit
        
    def open_position(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float
    ) -> bool:
        """Pozisyon aç"""
        can_open, reason = self.can_open_position(symbol)
        if not can_open:
            logger.warning(f"❌ Pozisyon açılamadı: {reason}")
            return False
            
        position = Position(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=datetime.now()
        )
        
        self.open_positions[symbol] = position
        logger.info(f"✅ Pozisyon açıldı: {symbol} {direction} @ {entry_price}")
        
        self._save_state()
        return True
        
    def close_position(self, symbol: str, exit_price: float) -> Optional[float]:
        """Pozisyon kapat ve PnL hesapla"""
        if symbol not in self.open_positions:
            return None
            
        position = self.open_positions[symbol]
        
        # PnL hesapla
        if position.direction == "LONG":
            pnl = (exit_price - position.entry_price) * position.quantity
            pnl_pct = (exit_price - position.entry_price) / position.entry_price
        else:
            pnl = (position.entry_price - exit_price) * position.quantity
            pnl_pct = (position.entry_price - exit_price) / position.entry_price
            
        # İstatistikleri güncelle
        self.daily_stats.total_trades += 1
        self.daily_stats.total_pnl += pnl
        
        if pnl > 0:
            self.daily_stats.wins += 1
        else:
            self.daily_stats.losses += 1
            self.daily_stats.current_drawdown = abs(min(0, self.daily_stats.total_pnl))
            
        # Pozisyonu kaldır
        del self.open_positions[symbol]
        
        logger.info(f"{'✅' if pnl > 0 else '❌'} Pozisyon kapatıldı: {symbol} PnL: {pnl:.2f} ({pnl_pct*100:.2f}%)")
        
        self._save_state()
        return pnl
        
    def update_position_pnl(self, symbol: str, current_price: float):
        """Pozisyon PnL güncelle"""
        if symbol in self.open_positions:
            position = self.open_positions[symbol]
            if position.direction == "LONG":
                position.pnl = (current_price - position.entry_price) * position.quantity
            else:
                position.pnl = (position.entry_price - current_price) * position.quantity
                
    def check_sl_tp(self, symbol: str, current_price: float) -> Optional[str]:
        """SL/TP kontrolü"""
        if symbol not in self.open_positions:
            return None
            
        position = self.open_positions[symbol]
        
        if position.direction == "LONG":
            if current_price <= position.stop_loss:
                return "SL"
            elif current_price >= position.take_profit:
                return "TP"
        else:
            if current_price >= position.stop_loss:
                return "SL"
            elif current_price <= position.take_profit:
                return "TP"
                
        return None
        
    def get_daily_stats(self) -> Dict:
        """Günlük istatistikleri getir"""
        win_rate = 0
        if self.daily_stats.total_trades > 0:
            win_rate = self.daily_stats.wins / self.daily_stats.total_trades
            
        return {
            'date': self.daily_stats.date,
            'trades': self.daily_stats.total_trades,
            'wins': self.daily_stats.wins,
            'losses': self.daily_stats.losses,
            'win_rate': win_rate,
            'pnl': self.daily_stats.total_pnl,
            'drawdown': self.daily_stats.current_drawdown,
            'open_positions': len(self.open_positions),
            'is_paused': self.is_paused
        }
        
    def reset_daily(self):
        """Günlük istatistikleri sıfırla"""
        self.daily_stats = DailyStats(date=str(date.today()))
        self.is_paused = False
        self._save_state()
        
    def _save_state(self):
        """Durumu kaydet"""
        state = {
            'daily_stats': {
                'date': self.daily_stats.date,
                'total_trades': self.daily_stats.total_trades,
                'wins': self.daily_stats.wins,
                'losses': self.daily_stats.losses,
                'total_pnl': self.daily_stats.total_pnl,
                'max_drawdown': self.daily_stats.max_drawdown,
                'current_drawdown': self.daily_stats.current_drawdown
            },
            'is_paused': self.is_paused,
            'open_positions': {
                k: {
                    'symbol': v.symbol,
                    'direction': v.direction,
                    'entry_price': v.entry_price,
                    'quantity': v.quantity,
                    'stop_loss': v.stop_loss,
                    'take_profit': v.take_profit,
                    'entry_time': v.entry_time.isoformat()
                }
                for k, v in self.open_positions.items()
            }
        }
        
        try:
            with open('nexus_risk_state.json', 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"State kaydetme hatası: {e}")
            
    def _load_state(self):
        """Durumu yükle"""
        if not os.path.exists('nexus_risk_state.json'):
            return
            
        try:
            with open('nexus_risk_state.json', 'r') as f:
                state = json.load(f)
                
            # Günlük stats
            ds = state.get('daily_stats', {})
            if ds.get('date') == str(date.today()):
                self.daily_stats = DailyStats(
                    date=ds['date'],
                    total_trades=ds.get('total_trades', 0),
                    wins=ds.get('wins', 0),
                    losses=ds.get('losses', 0),
                    total_pnl=ds.get('total_pnl', 0),
                    max_drawdown=ds.get('max_drawdown', 0),
                    current_drawdown=ds.get('current_drawdown', 0)
                )
                self.is_paused = state.get('is_paused', False)
                
            # Open positions
            for k, v in state.get('open_positions', {}).items():
                self.open_positions[k] = Position(
                    symbol=v['symbol'],
                    direction=v['direction'],
                    entry_price=v['entry_price'],
                    quantity=v['quantity'],
                    stop_loss=v['stop_loss'],
                    take_profit=v['take_profit'],
                    entry_time=datetime.fromisoformat(v['entry_time'])
                )
                
        except Exception as e:
            logger.error(f"State yükleme hatası: {e}")
