# app.py (v10.0 - Modern Professional GUI)
import asyncio
import logging
from stepped_tp_editor import SteppedTPEditorWindow
from filter_editor import FilterEditorWindow
from auto_optimizer import analyze_and_optimize
import threading
import queue
import time
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import sqlite3
import datetime
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import os
import json
import shutil
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates
from scipy import stats
from itertools import combinations
import warnings


os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

try:
    import ttkbootstrap as tb
    from ttkbootstrap.constants import *
except ImportError:
    print("ttkbootstrap gerekli: pip install ttkbootstrap")
    input("Çıkmak için Enter'a basın...")
    exit(1)

try:
    from backend import start_backend_worker
except ImportError as e:
    print(f"Backend bulunamadı: {e}")
    input("Çıkmak için Enter'a basın...")
    exit(1)

def adapt_datetime_iso(val):
    return val.isoformat()

def convert_timestamp(val):
    return datetime.datetime.fromisoformat(val.decode('utf-8'))

sqlite3.register_adapter(datetime.datetime, adapt_datetime_iso)
sqlite3.register_converter("DATETIME", convert_timestamp)

# Custom logging handler to forward backend logs to GUI
class QueueHandler(logging.Handler):
    """Handler that forwards log records to a queue for GUI display"""
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue
        self.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s', 
                                           datefmt='%H:%M:%S'))
    
    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_queue.put_nowait(msg)
        except Exception:
            pass  # Silently ignore errors to avoid blocking

class DatabaseManager:
    def __init__(self, db_name="trading_signals.db"):
        self.db_name = db_name
        self.conn = sqlite3.connect(
            self.db_name, 
            check_same_thread=False, 
            isolation_level=None,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES
        )
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.cursor = self.conn.cursor()
        self._ensure_tables()

    def _ensure_tables(self):
        """Tabloları oluştur veya güncelle"""
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                strategy TEXT NOT NULL,
                strength INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                tp_price REAL NOT NULL,
                sl_price REAL NOT NULL,
                status TEXT NOT NULL,
                confidence REAL,
                timestamp DATETIME NOT NULL,
                close_time DATETIME,
                priority TEXT DEFAULT 'MEDIUM',
                quality_score REAL DEFAULT 0.0,
                current_pnl_pct REAL DEFAULT 0.0,
                closed_pnl_pct REAL DEFAULT 0.0,
                close_price REAL DEFAULT 0.0,
                features TEXT,
                market_regime TEXT,
                global_sentiment TEXT
            )
        ''')
        
        try:
            self.cursor.execute("PRAGMA table_info(signals)")
            columns = [col[1] for col in self.cursor.fetchall()]
            
            new_columns = [
                ('quality_score', 'ALTER TABLE signals ADD COLUMN quality_score REAL DEFAULT 0.0'),
                ('current_pnl_pct', 'ALTER TABLE signals ADD COLUMN current_pnl_pct REAL DEFAULT 0.0'),
                ('closed_pnl_pct', 'ALTER TABLE signals ADD COLUMN closed_pnl_pct REAL DEFAULT 0.0'),
                ('close_price', 'ALTER TABLE signals ADD COLUMN close_price REAL DEFAULT 0.0'),
                ('features', 'ALTER TABLE signals ADD COLUMN features TEXT'),
                ('market_regime', 'ALTER TABLE signals ADD COLUMN market_regime TEXT'),
                ('global_sentiment', 'ALTER TABLE signals ADD COLUMN global_sentiment TEXT')
            ]
            
            for col_name, sql in new_columns:
                if col_name not in columns:
                    self.cursor.execute(sql)
            
            self.conn.commit()
        except Exception as e:
            print(f"DB güncelleme hatası: {e}")
            self.conn.rollback()

    def insert_signal(self, signal_data: Dict) -> int:
        try:
            # Features'ı JSON'a çevir
            features_json = "{}"
            if 'features' in signal_data:
                try:
                    features_json = json.dumps(signal_data['features'])
                except:
                    features_json = "{}"

            # Çifte kayıt kontrolü (Son 5 dakika içinde aynı sembol ve tipte sinyal var mı?)
            self.cursor.execute('''
                SELECT id FROM signals 
                WHERE symbol = ? AND signal_type = ? 
                AND timestamp >= datetime(?, '-5 minutes')
                AND status = 'OPEN'
            ''', (signal_data['symbol'], signal_data['signal_type'], signal_data['timestamp']))
            
            existing = self.cursor.fetchone()
            if existing:
                logging.warning(f"Çifte sinyal engellendi: {signal_data['symbol']} (ID: {existing[0]})")
                return existing[0]

            self.cursor.execute('''
                INSERT INTO signals (symbol, signal_type, strategy, strength, entry_price, 
                                   tp_price, sl_price, status, confidence, timestamp, priority, quality_score,
                                   features, market_regime, global_sentiment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                signal_data['symbol'], signal_data['signal_type'], signal_data['strategy'],
                signal_data['strength'], signal_data['entry_price'], signal_data['tp_price'], 
                signal_data['sl_price'], 'OPEN', signal_data['confidence'], 
                signal_data['timestamp'], signal_data.get('priority', 'MEDIUM'),
                signal_data.get('quality_score', 0.0),
                features_json,
                signal_data.get('market_regime', 'UNKNOWN'),
                signal_data.get('global_sentiment', 'UNKNOWN')
            ))
            self.conn.commit()
            return self.cursor.lastrowid
        except Exception as e:
            logging.error(f"DB insert hatası: {e}")
            return None

    def update_signal_status(self, signal_id: int, status: str, close_time: datetime.datetime, 
                           close_price: float = 0, pnl_percentage: float = 0):
        try:
            self.cursor.execute('''
                UPDATE signals SET status = ?, close_time = ?, close_price = ?, closed_pnl_pct = ? 
                WHERE id = ?
            ''', (status, close_time, close_price, pnl_percentage, signal_id))
            self.conn.commit()
        except Exception as e:
            logging.error(f"DB update hatası: {e}")

    def update_signal_pnl(self, signal_id: int, current_pnl: float):
        try:
            self.cursor.execute('''
                UPDATE signals SET current_pnl_pct = ? WHERE id = ?
            ''', (current_pnl, signal_id))
            self.conn.commit()
        except Exception as e:
            logging.error(f"DB PnL update hatası: {e}")

    def get_all_open_signals(self) -> List[Dict]:
        try:
            self.cursor.execute('''
                SELECT id, symbol, signal_type, tp_price, sl_price, entry_price, priority 
                FROM signals WHERE status = 'OPEN'
            ''')
            rows = self.cursor.fetchall()
            cols = [desc[0] for desc in self.cursor.description]
            return [dict(zip(cols, row)) for row in rows]
        except Exception as e:
            logging.error(f"Açık sinyal hatası: {e}")
            return []

    def get_signals_for_gui(self, limit=200) -> List[tuple]:
            try:
                # closed_pnl_pct ve close_price EKLENDİ
                self.cursor.execute('''
                    SELECT id, symbol, strategy, strength, signal_type, entry_price, 
                           tp_price, sl_price, status, timestamp, priority, 
                           current_pnl_pct, quality_score, confidence,
                           closed_pnl_pct, close_price 
                    FROM signals 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                ''', (limit,))
                return self.cursor.fetchall()
            except Exception as e:
                logging.error(f"Sinyal çekme hatası: {e}")
                return []

    def get_hourly_performance_stats(self, hours_back: int = 24) -> Dict[int, Dict[str, Any]]:
            try:
                hourly_stats = {}
                for hour in range(24):
                    self.cursor.execute('''
                        SELECT 
                            COUNT(*) as total,
                            SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins, -- DÜZELTİLDİ: PnL > 0 ise Win
                            SUM(closed_pnl_pct) as total_pnl
                        FROM signals 
                        WHERE status != 'OPEN' 
                        AND CAST(strftime('%H', timestamp) AS INTEGER) = ?
                        AND datetime(timestamp) >= datetime('now', '-' || ? || ' hours')
                    ''', (hour, hours_back))
                    
                    row = self.cursor.fetchone()
                    total = row[0] if row[0] else 0
                    wins = row[1] if row[1] else 0
                    total_pnl = row[2] if row[2] else 0.0
                    
                    hourly_stats[hour] = {
                        'total': total,
                        'wins': wins,
                        'win_rate': (wins / total * 100) if total > 0 else 0,
                        'total_pnl': total_pnl
                    }
                return hourly_stats
            except Exception as e:
                logging.error(f"Saatlik istatistik hatası: {e}")
                return {}

    def get_performance_stats(self) -> Dict[str, Any]:
            try:
                stats = {}
                # Priority Döngüsü
                for priority in ['HIGH', 'MEDIUM', 'LOW']:
                    self.cursor.execute('''
                        SELECT 
                            COUNT(*) as total,
                            SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins, -- DÜZELTİLDİ: PnL > 0 ise Win
                            SUM(closed_pnl_pct) as total_pnl
                        FROM signals 
                        WHERE priority = ? AND status != 'OPEN'
                    ''', (priority,))
                    
                    row = self.cursor.fetchone()
                    total = row[0] if row[0] else 0
                    wins = row[1] if row[1] else 0
                    total_pnl = row[2] if row[2] else 0.0
                    
                    stats[priority] = {
                        'total_trades': total,
                        'wins': wins,
                        'losses': total - wins,
                        'win_rate': (wins / total * 100) if total > 0 else 0,
                        'pnl_percentage': total_pnl
                    }
                
                # Toplam (TOTAL)
                self.cursor.execute('''
                    SELECT 
                        COUNT(*) as total,
                        SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins, -- DÜZELTİLDİ: PnL > 0 ise Win
                        SUM(closed_pnl_pct) as total_pnl,
                        AVG(closed_pnl_pct) as avg_pnl,
                        MAX(closed_pnl_pct) as max_pnl,
                        MIN(closed_pnl_pct) as min_pnl
                    FROM signals WHERE status != 'OPEN'
                ''')
                row = self.cursor.fetchone()
                total = row[0] if row[0] else 0
                wins = row[1] if row[1] else 0
                
                stats['TOTAL'] = {
                    'total_trades': total,
                    'wins': wins,
                    'losses': total - wins,
                    'win_rate': (wins / total * 100) if total > 0 else 0,
                    'pnl_percentage': row[2] if row[2] else 0.0,
                    'avg_pnl': row[3] if row[3] else 0.0,
                    'max_pnl': row[4] if row[4] else 0.0,
                    'min_pnl': row[5] if row[5] else 0.0
                }
                return stats
            except Exception as e:
                logging.error(f"Performans istatistik hatası: {e}")
                return {}    

    def get_latest_market_regime(self) -> str:
        """En son sinyalin piyasa rejimini getirir"""
        try:
            self.cursor.execute('SELECT market_regime FROM signals WHERE market_regime IS NOT NULL ORDER BY timestamp DESC LIMIT 1')
            row = self.cursor.fetchone()
            # Enum değerini temizle (MarketRegime.BULL -> BULL)
            if row and row[0]:
                regime = row[0]
                if "." in regime:
                    return regime.split(".")[-1]
                return regime
            return "Bilinmiyor"
        except:
            return "Bilinmiyor"

    def get_detailed_analytics(self) -> Dict[str, Any]:
        """Gelişmiş analiz verilerini getirir"""
        try:
            analytics = {}
            
            # 1. Market Regime Performansı
            self.cursor.execute('''
                SELECT 
                    market_regime,
                    COUNT(*) as total,
                    SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                    AVG(closed_pnl_pct) as avg_pnl
                FROM signals 
                WHERE status != 'OPEN' AND market_regime IS NOT NULL
                GROUP BY market_regime
            ''')
            analytics['regime_stats'] = [
                {'regime': row[0], 'total': row[1], 'wins': row[2], 
                 'win_rate': (row[2]/row[1]*100) if row[1]>0 else 0, 'avg_pnl': row[3]}
                for row in self.cursor.fetchall()
            ]
            
            # 2. Confidence Aralığı Performansı
            # 0-50, 50-60, 60-70, 70-80, 80-90, 90-100
            confidence_buckets = []
            for i in range(50, 100, 10):
                lower = i / 100.0
                upper = (i + 10) / 100.0
                self.cursor.execute('''
                    SELECT 
                        COUNT(*) as total,
                        SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                        AVG(closed_pnl_pct) as avg_pnl
                    FROM signals 
                    WHERE status != 'OPEN' AND confidence >= ? AND confidence < ?
                ''', (lower, upper))
                row = self.cursor.fetchone()
                if row and row[0] > 0:
                    confidence_buckets.append({
                        'range': f"%{i}-%{i+10}",
                        'total': row[0],
                        'wins': row[1],
                        'win_rate': (row[1]/row[0]*100) if row[0]>0 else 0,
                        'avg_pnl': row[2] if row[2] else 0
                    })
            analytics['confidence_stats'] = confidence_buckets
            
            # 3. En İyi 5 Coin
            self.cursor.execute('''
                SELECT symbol, COUNT(*) as total, SUM(closed_pnl_pct) as total_pnl
                FROM signals WHERE status != 'OPEN'
                GROUP BY symbol ORDER BY total_pnl DESC LIMIT 5
            ''')
            analytics['top_coins'] = [{'symbol': r[0], 'total': r[1], 'pnl': r[2]} for r in self.cursor.fetchall()]
            
            return analytics
        except Exception as e:
            logging.error(f"Detaylı analiz hatası: {e}")
            return {}

    def get_indicator_analytics(self) -> Dict[str, Any]:
        """Detaylı indikatör aralık analizi"""
        try:
            # Kapalı işlemleri al
            self.cursor.execute('''
                SELECT features, closed_pnl_pct 
                FROM signals 
                WHERE status != 'OPEN' AND features IS NOT NULL AND features != '{}'
                ORDER BY close_time DESC LIMIT 2000
            ''')
            
            rows = self.cursor.fetchall()
            
            if len(rows) < 10:
                return {'error': 'Yetersiz veri', 'min_required': 10, 'available': len(rows)}
            
            analytics = {
                'total_trades': len(rows),
                'rsi_ranges': [],
                'stoch_k_ranges': [],
                'stoch_d_ranges': [],
                'ema12_dist_ranges': [],
                'cci_ranges': [],
                'willr_ranges': [],
                'top_conditions': [],
                'worst_conditions': []
            }
            
            # Her indikatör için aralıklar tanımla
            rsi_buckets = [(0, 30), (30, 50), (50, 70), (70, 100)]
            stoch_buckets = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
            ema_buckets = [(-5, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 5)]
            cci_buckets = [(-300, -100), (-100, 0), (0, 100), (100, 300)]
            willr_buckets = [(-100, -80), (-80, -50), (-50, -20), (-20, 0)]
            
            def analyze_range(indicator_name, buckets):
                range_stats = []
                for lower, upper in buckets:
                    wins = 0
                    total = 0
                    pnl_sum = 0.0
                    
                    for features_json, pnl in rows:
                        try:
                            features = json.loads(features_json)
                            value = features.get(indicator_name)
                            if value is not None and lower <= value < upper:
                                total += 1
                                if pnl > 0:
                                    wins += 1
                                pnl_sum += pnl
                        except:
                            continue
                    
                    if total > 0:
                        range_stats.append({
                            'range': f"{lower}-{upper}",
                            'total': total,
                            'wins': wins,
                            'win_rate': round(wins / total * 100, 1),
                            'avg_pnl': round(pnl_sum / total, 2)
                        })
                
                return range_stats
            
            # İndikatör analizlerini çalıştır
            analytics['rsi_ranges'] = analyze_range('rsi_14', rsi_buckets)
            analytics['stoch_k_ranges'] = analyze_range('stoch_k', stoch_buckets)
            analytics['stoch_d_ranges'] = analyze_range('stoch_d', stoch_buckets)
            analytics['ema12_dist_ranges'] = analyze_range('ema12_dist_pct', ema_buckets)
            analytics['cci_ranges'] = analyze_range('cci_14', cci_buckets)
            analytics['willr_ranges'] = analyze_range('willr_14', willr_buckets)
            
            # Top kombinasyonlar bul (bu basitleştirilmiş versiyon, gerçekte daha detaylı olabilir)
            # Şimdilik en iyi tek indikatör aralıklarını gösterelim
            all_ranges = []
            for key in ['rsi_ranges', 'stoch_k_ranges', 'ema12_dist_ranges', 'cci_ranges', 'willr_ranges']:
                for r in analytics[key]:
                    if r['total'] >= 5:  # En az 5 işlem
                        all_ranges.append({
                            'condition': f"{key.replace('_ranges', '').upper()} {r['range']}",
                            'win_rate': r['win_rate'],
                            'total': r['total'],
                            'avg_pnl': r['avg_pnl']
                        })
            
            # Sırala ve top/worst al
            all_ranges.sort(key=lambda x: x['win_rate'], reverse=True)
            analytics['top_conditions'] = all_ranges[:5]
            analytics['worst_conditions'] = all_ranges[-5:][::-1]  # En kötü 5'i ters çevir
            
            return analytics
            
        except Exception as e:
            logging.error(f"İndikatör analiz hatası: {e}")
            return {'error': str(e)}

    def generate_optimal_config(self) -> Dict[str, Any]:
        """Analiz sonuçlarına göre optimal config öner - YENİ VERSİYON"""
        try:
            recommendations = {
                'filters': {},
                'reasoning': [],
                'confidence_level': 'medium'
            }
            
            # 1. PROFIL ANALİZİNDEN ÖNERİLER
            profiles_data = self.get_winner_loser_profiles()
            if 'error' not in profiles_data and profiles_data.get('profiles'):
                profiles = profiles_data['profiles']
                
                # En iyi ayırıcı profilleri kullan
                sorted_profiles = sorted(profiles.items(), key=lambda x: x[1]['cohens_d'], reverse=True)
                
                for key, prof in sorted_profiles[:3]:  # Top 3
                    if prof['separation_quality'] in ['EXCELLENT', 'HIGH'] and prof['statistically_significant']:
                        # Kazanan profilinin Q75'ini kullan (üst çeyrek)
                        threshold = prof['winner_q75']
                        
                        # Config key'i belirle
                        if 'rsi' in key:
                            config_key = 'MAX_RSI'
                            recommendations['filters'][config_key] = int(threshold)
                            recommendations['reasoning'].append(
                                f"RSI {prof['winner_mean']:.1f}±{prof['winner_std']:.1f} kazanan profil → MAX_RSI={int(threshold)}"
                            )
                        elif 'stoch_k' in key:
                            config_key = 'MAX_STOCH_K'
                            recommendations['filters'][config_key] = int(threshold)
                            recommendations['reasoning'].append(
                                f"Stoch_K {prof['winner_mean']:.1f}±{prof['winner_std']:.1f} kazanan profil → MAX_STOCH_K={int(threshold)}"
                            )
                        elif 'cci' in key:
                            config_key = 'MAX_CCI_14'
                            recommendations['filters'][config_key] = int(threshold) if threshold > 0 else int(threshold)
                            recommendations['reasoning'].append(
                                f"CCI kazanan profil: {prof['winner_mean']:.1f} (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'willr' in key:
                            config_key = 'MAX_WILLR_14'
                            recommendations['filters'][config_key] = int(threshold)
                            recommendations['reasoning'].append(
                                f"Williams %R kazanan profil: {prof['winner_mean']:.1f} (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'ema_12' in key:
                            config_key = 'MAX_EMA12_DIST'
                            recommendations['filters'][config_key] = round(threshold, 2)
                            recommendations['reasoning'].append(
                                f"EMA12 Uzaklık kazanan profil: {prof['winner_mean']:.2f}% (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'atr_pct' in key:
                            config_key = 'MAX_ATR_PERCENT'
                            recommendations['filters'][config_key] = round(threshold, 2)
                            recommendations['reasoning'].append(
                                f"ATR (Volatilite) kazanan profil: {prof['winner_mean']:.2f}% (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'bb_width' in key:
                            config_key = 'MAX_BB_WIDTH'
                            recommendations['filters'][config_key] = round(threshold, 2)
                            recommendations['reasoning'].append(
                                f"BB Width kazanan profil: {prof['winner_mean']:.2f} (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'btc_corr' in key:
                            config_key = 'MIN_BTC_CORR'
                            recommendations['filters'][config_key] = round(prof['winner_q25'], 2) # Alt çeyrek
                            recommendations['reasoning'].append(
                                f"BTC Korelasyon kazanan profil: {prof['winner_mean']:.2f} (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'adx' in key:
                            config_key = 'MIN_TREND_STRENGTH'
                            recommendations['filters'][config_key] = round(prof['winner_q25'], 2)
                            recommendations['reasoning'].append(
                                f"Trend Gücü (ADX) kazanan profil: {prof['winner_mean']:.1f} (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'price_change' in key:
                            config_key = 'MAX_PRICE_CHANGE_5M'
                            recommendations['filters'][config_key] = round(threshold, 2)
                            recommendations['reasoning'].append(
                                f"Fiyat Değişimi (5dk) kazanan profil: {prof['winner_mean']:.2f}% (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'dist_to_res' in key:
                            config_key = 'MIN_DIST_TO_RES'
                            recommendations['filters'][config_key] = round(prof['winner_q25'], 2)
                            recommendations['reasoning'].append(
                                f"Direnç Uzaklığı kazanan profil: {prof['winner_mean']:.2f}% (Effect size: {prof['cohens_d']:.2f})"
                            )
                        elif 'dist_to_sup' in key:
                            config_key = 'MIN_DIST_TO_SUP'
                            recommendations['filters'][config_key] = round(prof['winner_q25'], 2)
                            recommendations['reasoning'].append(
                                f"Destek Uzaklığı kazanan profil: {prof['winner_mean']:.2f}% (Effect size: {prof['cohens_d']:.2f})"
                            )
            
            # 2. FEATURE IMPORTANCE'DAN ÖNERİLER
            importances = self.calculate_feature_importance()
            if importances and len(importances) >= 2:
                top_indicator = importances[0]
                recommendations['reasoning'].append(
                    f"En önemli indikatör: {top_indicator['indicator'].upper()} (Skor: {top_indicator['importance_score']:.1f}%)"
                )
                
                # En az önemli olanı göster
                if len(importances) > 3:
                    least_important = importances[-1]
                    if least_important['importance_score'] < 10:
                        recommendations['reasoning'].append(
                            f"Düşük öneme sahip: {least_important['indicator'].upper()} (Skor: {least_important['importance_score']:.1f}%) - filtreyi gevşetebilirsin"
                        )
            
            # 3. CONFIDENCE OPTİMİZASYONU (Kazanan işlemlerin ortalama güveni)
            self.cursor.execute('''
                SELECT AVG(confidence) 
                FROM signals 
                WHERE status != 'OPEN' AND closed_pnl_pct > 0
            ''')
            result = self.cursor.fetchone()
            if result and result[0]:
                avg_winning_conf = result[0]
                recommended_conf = round(max(0.45, avg_winning_conf - 0.05), 2)
                recommendations['filters']['MIN_CONFIDENCE'] = recommended_conf
                recommendations['reasoning'].append(
                    f"Kazanan işlemlerde ort. güven %{avg_winning_conf*100:.1f} → MIN_CONFIDENCE={recommended_conf}"
                )
            
            # 4. GÜVEN SEVİYESİ
            # Veri sayısına göre
            self.cursor.execute('SELECT COUNT(*) FROM signals WHERE status != "OPEN"')
            total_closed = self.cursor.fetchone()[0]
            
            if total_closed >= 50:
                recommendations['confidence_level'] = 'high'
            elif total_closed >= 20:
                recommendations['confidence_level'] = 'medium'
            else:
                recommendations['confidence_level'] = 'low'
            
            # 5. BACKTEST SIMULATION (What-If)
            if recommendations['filters']:
                sim_result = self.backtest_recommendations(recommendations['filters'])
                if 'error' not in sim_result:
                    recommendations['backtest'] = sim_result
            
            # 6. ZAMAN ANALİZİ
            time_analysis = self.analyze_time_patterns()
            if 'error' not in time_analysis:
                recommendations['time_analysis'] = time_analysis
            
            # Hiç öneri yoksa
            if not recommendations['reasoning']:
                recommendations['reasoning'].append("Henüz yeterli veri yok, bot çalıştıkça öneriler gelişecek.")
            
            # 2. FEATURE IMPORTANCE İLE SMART SCORE AĞIRLIKLARINI GÜNCELLE
            importances = self.calculate_feature_importance()
            if importances:
                recommendations['smart_score_settings'] = {}
                
                # Varsayılan Ağırlıklar (Base Weights)
                new_weights = {
                    "WEIGHT_RSI": 15,
                    "WEIGHT_STOCH": 10,
                    "WEIGHT_TREND": 20,
                    "WEIGHT_VOLATILITY": 15,
                    "WEIGHT_CONTEXT": 20,
                    "WEIGHT_VOLUME": 10,
                    "WEIGHT_MOMENTUM": 10
                }
                
                # Analiz sonuçlarına göre dinamik güncelleme
                for imp in importances:
                    score_boost = int(imp['importance_score'] / 2) # Importance score'un yarısı kadar boost
                    
                    if 'rsi' in imp['indicator']:
                        new_weights['WEIGHT_RSI'] = 15 + score_boost
                    elif 'stoch' in imp['indicator']:
                        new_weights['WEIGHT_STOCH'] = 10 + score_boost
                    elif 'adx' in imp['indicator'] or 'ema' in imp['indicator']:
                        new_weights['WEIGHT_TREND'] = 20 + score_boost
                    elif 'atr' in imp['indicator'] or 'bb' in imp['indicator']:
                        new_weights['WEIGHT_VOLATILITY'] = 15 + score_boost
                    elif 'btc' in imp['indicator']:
                        new_weights['WEIGHT_CONTEXT'] = 20 + score_boost
                    elif 'volume' in imp['indicator'] or 'mfi' in imp['indicator']:
                        new_weights['WEIGHT_VOLUME'] = 10 + score_boost
                        
                recommendations['smart_score_settings'] = new_weights
                recommendations['reasoning'].append("Smart Score ağırlıkları özellik önemine göre güncellendi.")

            return recommendations
            
        except Exception as e:
            logging.error(f"Optimizasyon hatası: {e}")
            return {'error': str(e)}
    
    def get_winner_loser_profiles(self) -> Dict[str, Any]:
        """Kazanan vs Kaybeden işlem profillerini çıkar"""
        try:
            # İşlemleri al
            self.cursor.execute('''
                SELECT features, closed_pnl_pct 
                FROM signals 
                WHERE status != 'OPEN' AND features IS NOT NULL AND features != '{}'
                ORDER BY close_time DESC LIMIT 2000
            ''')
            
            rows = self.cursor.fetchall()
            if len(rows) < 10:
                return {'error': 'Yetersiz veri (min 10 işlem)', 'available': len(rows)}
            
            # Verileri topla
            data = {
                'rsi_14': {'winners': [], 'losers': []},
                'stoch_k': {'winners': [], 'losers': []},
                'ema_12_dist': {'winners': [], 'losers': []},  # FIXED
                'cci_14': {'winners': [], 'losers': []},
                'willr_14': {'winners': [], 'losers': []},
                'atr_pct': {'winners': [], 'losers': []},
                'bb_width': {'winners': [], 'losers': []},
                'btc_corr_20': {'winners': [], 'losers': []},
                'adx_14': {'winners': [], 'losers': []},
                'price_change_5m': {'winners': [], 'losers': []},
                'dist_to_res': {'winners': [], 'losers': []},
                'dist_to_sup': {'winners': [], 'losers': []}
            }
            
            winner_count = 0
            loser_count = 0
            
            for features_json, pnl in rows:
                try:
                    features = json.loads(features_json)
                    is_winner = pnl > 0
                    
                    if is_winner: winner_count += 1
                    else: loser_count += 1
                    
                    for key in data.keys():
                        val = features.get(key)
                        if val is not None:
                            if is_winner: data[key]['winners'].append(val)
                            else: data[key]['losers'].append(val)
                except:
                    continue
            
            if winner_count < 3 or loser_count < 3:
                return {'error': 'Yetersiz kazanan/kaybeden işlem (min 3 er tane)'}
            
            # İstatistiksel analiz
            profiles = {}
            for key, values in data.items():
                winners = np.array(values['winners'])
                losers = np.array(values['losers'])
                
                if len(winners) > 0 and len(losers) > 0:
                    # T-test
                    # Varyans kontrolü (Sıfır varyans hatasını önle)
                    if np.std(winners) == 0 and np.std(losers) == 0:
                        p_value = 1.0
                        t_stat = 0.0
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            t_stat, p_value = stats.ttest_ind(winners, losers, equal_var=False)
                    
                    # Cohen's d (Effect Size)
                    n1, n2 = len(winners), len(losers)
                    s1, s2 = np.std(winners, ddof=1), np.std(losers, ddof=1)
                    denominator = n1 + n2 - 2
                    if denominator > 0:
                        s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / denominator)
                    else:
                        s_pooled = 0
                    cohens_d = (np.mean(winners) - np.mean(losers)) / s_pooled if s_pooled != 0 else 0
                    
                    # Separation Quality
                    sep_quality = "LOW"
                    if abs(cohens_d) > 0.8 and p_value < 0.05: sep_quality = "EXCELLENT"
                    elif abs(cohens_d) > 0.5 and p_value < 0.10: sep_quality = "HIGH"
                    elif abs(cohens_d) > 0.2: sep_quality = "MEDIUM"
                    
                    profiles[key] = {
                        'winner_mean': float(np.mean(winners)),
                        'winner_std': float(np.std(winners)),
                        'winner_median': float(np.median(winners)),
                        'winner_q25': float(np.percentile(winners, 25)),
                        'winner_q75': float(np.percentile(winners, 75)),
                        'loser_mean': float(np.mean(losers)),
                        'loser_std': float(np.std(losers)),
                        'p_value': float(p_value),
                        'cohens_d': float(cohens_d),
                        'separation_quality': sep_quality,
                        'statistically_significant': p_value < 0.05
                    }
            
            return {
                'profiles': profiles,
                'winner_count': winner_count,
                'loser_count': loser_count
            }
            
        except Exception as e:
            logging.error(f"Profil analiz hatası: {e}")
            return {'error': str(e)}

    def mine_winning_patterns(self, min_support: int = 5, min_win_rate: float = 0.75) -> List[Dict[str, Any]]:
        """
        Pattern Mining: Yüksek win rate'e sahip indikatör kombinasyonlarını bul
        (Apriori benzeri yaklaşım)
        """
        try:
            # İşlemleri al
            self.cursor.execute('''
                SELECT features, closed_pnl_pct 
                FROM signals 
                WHERE status != 'OPEN' AND features IS NOT NULL AND features != '{}'
                ORDER BY close_time DESC LIMIT 2000
            ''')
            
            rows = self.cursor.fetchall()
            if len(rows) < 10:
                return []
            
            # Veriyi discretize et (kategorik hale getir)
            transactions = []
            outcomes = []  # 1: Win, 0: Loss
            
            for features_json, pnl in rows:
                try:
                    features = json.loads(features_json)
                    items = []
                    
                    # RSI
                    rsi = features.get('rsi_14')
                    if rsi:
                        if rsi < 30: items.append('RSI<30')
                        elif rsi < 40: items.append('RSI<40')
                        elif rsi < 50: items.append('RSI<50')
                        elif rsi > 70: items.append('RSI>70')
                        elif rsi > 60: items.append('RSI>60')
                    
                    # Stoch
                    stoch = features.get('stoch_k')
                    if stoch:
                        if stoch < 20: items.append('Stoch<20')
                        elif stoch < 30: items.append('Stoch<30')
                        elif stoch > 80: items.append('Stoch>80')
                    
                    # EMA Dist
                    ema_dist = features.get('ema_12_dist')  # FIXED
                    if ema_dist:
                        if ema_dist < -1.0: items.append('EMA<-1%')
                        elif ema_dist < -0.5: items.append('EMA<-0.5%')
                        elif ema_dist > 1.0: items.append('EMA>1%')
                    
                    # CCI
                    cci = features.get('cci_14')
                    if cci:
                        if cci < -100: items.append('CCI<-100')
                        elif cci > 100: items.append('CCI>100')
                    
                    transactions.append(set(items))
                    outcomes.append(1 if pnl > 0 else 0)
                    
                except:
                    continue
            
            # Pattern arama (2'li ve 3'lü kombinasyonlar)
            patterns = []
            
            # Tüm olası itemları bul
            all_items = set().union(*transactions)
            
            # 1'li, 2'li ve 3'lü kombinasyonlar
            for r in range(1, 4):
                for combo in combinations(all_items, r):
                    combo_set = set(combo)
                    
                    # Support ve Win Rate hesapla
                    support = 0
                    wins = 0
                    
                    for i, t in enumerate(transactions):
                        if combo_set.issubset(t):
                            support += 1
                            if outcomes[i] == 1:
                                wins += 1
                    
                    if support >= min_support:
                        win_rate = wins / support
                        if win_rate >= min_win_rate:
                            # Lift hesapla (Pattern win rate / Genel win rate)
                            global_win_rate = sum(outcomes) / len(outcomes)
                            lift = win_rate / global_win_rate if global_win_rate > 0 else 0
                            
                            patterns.append({
                                'pattern': " + ".join(combo),
                                'support': support,
                                'wins': wins,
                                'win_rate': round(win_rate * 100, 1),
                                'lift': round(lift, 2)
                            })
            
            # Lift'e göre sırala
            patterns.sort(key=lambda x: x['lift'], reverse=True)
            
            return patterns
            
        except Exception as e:
            logging.error(f"Pattern mining hatası: {e}")
            return []

    def calculate_feature_importance(self) -> List[Dict[str, Any]]:
        """
        Feature Importance: Hangi indikatörler win/loss üzerinde en etkili?
        Point-biserial correlation kullanır.
        """
        try:
            # İşlemleri al
            self.cursor.execute('''
                SELECT features, closed_pnl_pct 
                FROM signals 
                WHERE status != 'OPEN' AND features IS NOT NULL AND features != '{}'
                ORDER BY close_time DESC LIMIT 2000
            ''')
            
            rows = self.cursor.fetchall()
            if len(rows) < 10:
                return []
            
            # Verileri hazırla
            indicators = {
                'rsi_14': [],
                'stoch_k': [],
                'ema_12_dist': [],  # FIXED
                'cci_14': [],
                'willr_14': [],
                'atr_pct': [],
                'bb_width': [],
                'btc_corr_20': [],
                'adx_14': [],
                'price_change_5m': [],
                'dist_to_res': [],
                'dist_to_sup': []
            }
            binary_results = []  # 1: Win, 0: Loss
            
            for features_json, pnl in rows:
                try:
                    features = json.loads(features_json)
                    is_winner = 1 if pnl > 0 else 0
                    
                    # Tüm indikatörlerin var olduğundan emin ol
                    has_all = True
                    temp_values = {}
                    
                    for key in indicators.keys():
                        val = features.get(key)
                        if val is None:
                            has_all = False
                            break
                        temp_values[key] = val
                    
                    if has_all:
                        for key, val in temp_values.items():
                            indicators[key].append(val)
                        binary_results.append(is_winner)
                        
                except:
                    continue
            
            if len(binary_results) < 10:
                return []
            
            # Her indikatör için point-biserial correlation
            importances = []
            for key, values in indicators.items():
                if len(values) == len(binary_results):
                    values_arr = np.array(values)
                    
                    # Constant array kontrolü (hepsi aynı değerse correlation hesaplanamaz)
                    if np.std(values_arr) == 0:
                        # Sabit değerler için varsayılan 0 korelasyon ata (uyarı vermeden)
                        importances.append({
                            'indicator': key,
                            'correlation': 0.0,
                            'abs_correlation': 0.0,
                            'p_value': 1.0,
                            'significant': False,
                            'importance_score': 0.0,
                            'note': 'constant_value'
                        })
                        continue
                    
                    try:
                        # Point-biserial correlation
                        correlation, p_value = stats.pointbiserialr(binary_results, values_arr)
                        
                        # Mutlak değer al (yön önemli değil, etki büyüklüğü önemli)
                        abs_corr = abs(correlation)
                        
                        importances.append({
                            'indicator': key,
                            'correlation': round(correlation, 3),
                            'abs_correlation': round(abs_corr, 3),
                            'p_value': round(p_value, 4),
                            'significant': p_value < 0.05,
                            'importance_score': round(abs_corr * 100, 1)  # 0-100 skala
                        })
                    except Exception as e:
                        # Hata durumunda da varsayılan değer ata (uyarı vermeden)
                        importances.append({
                            'indicator': key,
                            'correlation': 0.0,
                            'abs_correlation': 0.0,
                            'p_value': 1.0,
                            'significant': False,
                            'importance_score': 0.0,
                            'note': 'calculation_error'
                        })
                        continue
            
            # Importance score'a göre sırala
            importances.sort(key=lambda x: x['abs_correlation'], reverse=True)
            
            # Rank ekle
            for i, imp in enumerate(importances, 1):
                imp['rank'] = i
            
            return importances
            
        except Exception as e:
            logging.error(f"Feature importance hatası: {e}")
            return []

    def backtest_recommendations(self, proposed_filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        'What-If' Simülasyonu: Önerilen filtreleri geçmiş verilere uygula
        """
        try:
            # İşlemleri al
            self.cursor.execute('''
                SELECT features, closed_pnl_pct, confidence 
                FROM signals 
                WHERE status != 'OPEN' AND features IS NOT NULL AND features != '{}'
            ''')
            
            rows = self.cursor.fetchall()
            if len(rows) < 10:
                return {'error': 'Yetersiz veri (min 10 işlem)'}
            
            # 1. Mevcut Durum (Baseline)
            baseline_trades = 0
            baseline_wins = 0
            baseline_pnl = 0.0
            
            # 2. Simülasyon Durumu
            sim_trades = 0
            sim_wins = 0
            sim_pnl = 0.0
            
            for features_json, pnl, confidence in rows:
                try:
                    features = json.loads(features_json)
                    
                    # Baseline (Tüm işlemler)
                    baseline_trades += 1
                    if pnl > 0: baseline_wins += 1
                    baseline_pnl += pnl
                    
                    # Simülasyon (Filtreleri uygula)
                    passed = True
                    
                    # Confidence kontrolü
                    if 'MIN_CONFIDENCE' in proposed_filters:
                        if confidence < proposed_filters['MIN_CONFIDENCE']:
                            passed = False
                    
                    # İndikatör kontrolleri
                    if passed:
                        for key, limit in proposed_filters.items():
                            if key == 'MIN_CONFIDENCE': continue
                            
                            # Feature mapping (Config Key -> Feature Key)
                            feature_key = None
                            if key == 'MAX_RSI': feature_key = 'rsi_14'
                            elif key == 'MAX_STOCH_K': feature_key = 'stoch_k'
                            elif key == 'MAX_CCI_14': feature_key = 'cci_14'
                            elif key == 'MAX_WILLR_14': feature_key = 'willr_14'
                            elif key == 'MAX_EMA12_DIST': feature_key = 'ema_12_dist'  # FIXED
                            
                            if feature_key and feature_key in features:
                                val = features[feature_key]
                                if val is not None and val > limit:
                                    passed = False
                                    break
                    
                    if passed:
                        sim_trades += 1
                        if pnl > 0: sim_wins += 1
                        sim_pnl += pnl
                        
                except:
                    continue
            
            # Sonuçları hesapla
            baseline_win_rate = (baseline_wins / baseline_trades * 100) if baseline_trades > 0 else 0
            sim_win_rate = (sim_wins / sim_trades * 100) if sim_trades > 0 else 0
            
            return {
                'baseline': {
                    'total_trades': baseline_trades,
                    'win_rate': round(baseline_win_rate, 1),
                    'total_pnl': round(baseline_pnl, 2),
                    'avg_pnl': round(baseline_pnl / baseline_trades, 2) if baseline_trades > 0 else 0
                },
                'simulation': {
                    'total_trades': sim_trades,
                    'win_rate': round(sim_win_rate, 1),
                    'total_pnl': round(sim_pnl, 2),
                    'avg_pnl': round(sim_pnl / sim_trades, 2) if sim_trades > 0 else 0
                },
                'improvement': {
                    'win_rate_change': round(sim_win_rate - baseline_win_rate, 1),
                    'pnl_change': round(sim_pnl - baseline_pnl, 2),
                    'trade_reduction_pct': round((1 - sim_trades/baseline_trades) * 100, 1) if baseline_trades > 0 else 0
                }
            }
            
        except Exception as e:
            logging.error(f"Backtest hatası: {e}")
            return {'error': str(e)}

    def analyze_time_patterns(self) -> Dict[str, Any]:
        """
        Zaman Bazlı Analiz: En iyi/kötü işlem saatlerini bul
        """
        try:
            self.cursor.execute('''
                SELECT timestamp, closed_pnl_pct 
                FROM signals 
                WHERE status != 'OPEN'
            ''')
            
            rows = self.cursor.fetchall()
            if len(rows) < 10:
                return {'error': 'Yetersiz veri'}
            
            hourly_stats = {h: {'wins': 0, 'total': 0, 'pnl': 0.0} for h in range(24)}
            
            for ts_str, pnl in rows:
                try:
                    # Timestamp formatı: YYYY-MM-DD HH:MM:SS
                    dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    hour = dt.hour
                    
                    hourly_stats[hour]['total'] += 1
                    if pnl > 0: hourly_stats[hour]['wins'] += 1
                    hourly_stats[hour]['pnl'] += pnl
                except:
                    continue
            
            # Session analizi
            sessions = {
                'ASIAN (00-08)': {'hours': range(0, 8), 'wins': 0, 'total': 0},
                'EUROPE (08-16)': {'hours': range(8, 16), 'wins': 0, 'total': 0},
                'US (16-24)': {'hours': range(16, 24), 'wins': 0, 'total': 0}
            }
            
            for h, stats in hourly_stats.items():
                if stats['total'] > 0:
                    for sess_name, sess_data in sessions.items():
                        if h in sess_data['hours']:
                            sess_data['total'] += stats['total']
                            sess_data['wins'] += stats['wins']
            
            # Sonuçları formatla
            session_results = []
            for name, data in sessions.items():
                win_rate = (data['wins'] / data['total'] * 100) if data['total'] > 0 else 0
                session_results.append({
                    'session': name,
                    'win_rate': round(win_rate, 1),
                    'total': data['total']
                })
            
            # En iyi saatleri bul (min 3 işlem)
            valid_hours = [
                (h, s['wins']/s['total']*100) 
                for h, s in hourly_stats.items() 
                if s['total'] >= 3
            ]
            valid_hours.sort(key=lambda x: x[1], reverse=True)
            
            best_hours = [f"{h:02d}:00" for h, wr in valid_hours[:3]]
            
            return {
                'sessions': session_results,
                'best_hours': best_hours,
                'hourly_stats': hourly_stats
            }
            
        except Exception as e:
            logging.error(f"Zaman analizi hatası: {e}")
            return {'error': str(e)}

    def get_daily_performance(self, days_back: int = 7) -> pd.DataFrame:
            try:
                self.cursor.execute('''
                    SELECT 
                        DATE(timestamp) as date,
                        COUNT(*) as total_signals,
                        SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins, -- DÜZELTİLDİ: PnL > 0 ise Win
                        SUM(closed_pnl_pct) as total_pnl,
                        AVG(closed_pnl_pct) as avg_pnl
                    FROM signals 
                    WHERE status != 'OPEN'
                    AND datetime(timestamp) >= datetime('now', '-' || ? || ' days')
                    GROUP BY DATE(timestamp)
                    ORDER BY date DESC
                ''', (days_back,))
                
                rows = self.cursor.fetchall()
                if not rows:
                    return pd.DataFrame(columns=['date', 'total_signals', 'wins', 'win_rate', 'total_pnl', 'avg_pnl'])
                    
                data = []
                for row in rows:
                    total = row[1]
                    wins = row[2]
                    data.append({
                        'date': row[0],
                        'total_signals': total,
                        'wins': wins,
                        'win_rate': (wins / total * 100) if total > 0 else 0,
                        'total_pnl': row[3] if row[3] else 0.0,
                        'avg_pnl': row[4] if row[4] else 0.0
                    })
                return pd.DataFrame(data)
            except Exception as e:
                logging.error(f"Günlük performans hatası: {e}")
                return pd.DataFrame()
    
    def get_symbol_performance(self, limit: int = 10) -> List[tuple]:
            try:
                self.cursor.execute('''
                    SELECT 
                        symbol,
                        COUNT(*) as total,
                        SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins, -- DÜZELTİLDİ: PnL > 0 ise Win
                        SUM(closed_pnl_pct) as total_pnl
                    FROM signals 
                    WHERE status != 'OPEN'
                    GROUP BY symbol
                    ORDER BY total_pnl DESC
                    LIMIT ?
                ''', (limit,))
                return self.cursor.fetchall()
            except Exception as e:
                logging.error(f"Sembol performans hatası: {e}")
                return []

    def close_db(self):
        self.conn.close()

class ModernTradingApp:
    def __init__(self, root: tb.Window):
        self.is_running = True
        self.root = root
        self.root.title("🚀 AI Trading Platform v10.0 - Professional Edition")
        self.root.geometry("1600x900")
        self.root.minsize(1400, 800)
        
        self.style = tb.Style("darkly")
        self.db = DatabaseManager()
        self.config_file = "config.json"
        self.load_config()
        self.current_market_regime = "Bilinmiyor" # YENİ: Canlı piyasa rejimi takibi
        
        self.queues = {
            "volatile": queue.Queue(),
            "focus": queue.Queue(), 
            "log": queue.Queue(),
            "db_signal_queue": queue.Queue(),
            "tracker_start_queue": queue.Queue(),
            "db_update_queue": queue.Queue(),
            "perf_update_queue": queue.Queue(),
            "tracker_gui_update": queue.Queue(),
            "telegram_queue": queue.Queue()
        }
        
        self.setup_ui()
        self.setup_logging()  # Now properly implemented below
        
        open_signals = self.db.get_all_open_signals()
        self.backend_thread = threading.Thread(
            target=start_backend_worker,
            args=(self.queues, open_signals),
            daemon=True
        )
        self.backend_thread.start()
        
        self.poll_queues()
        # İlk refresh'i biraz geciktir (UI elemanları hazır olsun)
        self.root.after(1000, self.refresh_data)
        self.root.after(10000, self.auto_refresh_stats)  # 5s → 10s (UI tam yüklenir)
    
    def setup_logging(self):
        """Logging sistemini kur ve backend loglarını GUI'ye yönlendir"""
        # Root logger'ı yapılandır
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        
        # Konsol handler (terminal için)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                                             datefmt='%Y-%m-%d %H:%M:%S')
        console_handler.setFormatter(console_formatter)
        
        # Queue handler (GUI log sekmesi için)
        queue_handler = QueueHandler(self.queues["log"])
        queue_handler.setLevel(logging.INFO)
        
        # Handler'ları ekle (sadece bir kere)
        if not root_logger.handlers:
            root_logger.addHandler(console_handler)
            root_logger.addHandler(queue_handler)
            logging.info("✅ Logger sistemi başlatıldı - Backend logları GUI'ye yönlendiriliyor")
        else:
            # Eğer handler'lar zaten varsa, sadece queue handler'ı ekle
            has_queue_handler = any(isinstance(h, QueueHandler) for h in root_logger.handlers)
            if not has_queue_handler:
                root_logger.addHandler(queue_handler)
                logging.info("✅ Queue handler eklendi - Backend logları GUI'de görünecek")

    def load_config(self):
        """Ayarları yükle"""
        default_config = {
            "telegram": {
                "bot_token": "", "chat_id": "", "enabled": False,
                "send_signals": True, "send_results": True, "send_reports": True
            },
            "trading": {
                "min_confidence": 0.64, "max_open_positions": 10, "risk_per_trade": 1.0
            },
            "enabled_features": {
                "SMART_LEARNING_ENABLED": True,
                "FILTER_STOCH_ENABLED": True,
                "FILTER_PRICE_DIST_ENABLED": True,
                "FILTER_VOLATILITY_RSI_ENABLED": True,
                "FILTER_CORR_TREND_ENABLED": True,
                "FILTER_RISK_MGT_ENABLED": True
            },
            "filters": {
                "MIN_CONFIDENCE_HIGH": 0.55, "MIN_CONFIDENCE_MEDIUM": 0.45, "MIN_CONFIDENCE_LOW": 0.40,
                "MAX_STOCH_K": 50.0, "MAX_STOCH_D": 50.0, "MIN_STOCH_RSI_K": 20.0, "MAX_STOCH_RSI_K": 100.0,
                "MIN_PRICE_CHANGE_5M": -0.35, "MAX_PRICE_CHANGE_5M": 2.0,
                "MIN_DIST_TO_RES": 1.8, "MAX_DIST_TO_RES": 8.5, "MIN_DIST_TO_SUP": 0.8,
                "MAX_ATR_PERCENT": 1.0, "MAX_BB_WIDTH": 3.8,
                "RSI_OVERBOUGHT": 78, "RSI_OVERSOLD": 48,
                "MIN_BTC_CORR": 0.30, "MAX_BTC_CORR": 1.0,
                "MIN_TREND_STRENGTH": 0.15, "MAX_TREND_STRENGTH": 0.7,
                "TRAILING_STOP_ENABLED": True, "TRAILING_STOP_ACTIVATION": 0.5, "TRAILING_STOP_DISTANCE": 0.3,
                "PARTIAL_TP_ENABLED": True,
                # YENİ STRATEJİ AYARLARI
                "TP_PCT_HIGH": 1.8, "SL_PCT_HIGH": 1.0,
                "TP_PCT_MEDIUM": 1.5, "SL_PCT_MEDIUM": 1.0,
                "TP_PCT_LOW": 1.0, "SL_PCT_LOW": 0.6,
                "PARTIAL_TP_1_TARGET": 1.0, "PARTIAL_TP_1_AMOUNT": 50,
                "PARTIAL_TP_2_TARGET": 1.5, "PARTIAL_TP_2_AMOUNT": 30,
                "PARTIAL_TP_3_TARGET": 2.25, "PARTIAL_TP_3_AMOUNT": 20,
                # KADEMELİ TRAILING STOP
                "STEPPED_TRAILING_ENABLED": False,
                "STEPPED_TRAILING_LEVELS": "1.0, 1.2, 1.5, 1.8, 2.0"
            }
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
                # Eksik anahtarları default config'den ekle (iç içe)
                for key, value in default_config.items():
                    if key not in loaded_config:
                        loaded_config[key] = value
                    elif isinstance(value, dict):
                         for sub_key, sub_value in value.items():
                             if sub_key not in loaded_config[key]:
                                 loaded_config[key][sub_key] = sub_value
                self.config = loaded_config
            except Exception as e:
                logging.warning(f"Config yükleme hatası, default'a dönülüyor: {e}")
                self.config = default_config
        else:
            self.config = default_config
        
        self.save_config()


    def save_config(self):
        """Ayarları kaydet"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
        except Exception as e:
            logging.error(f"Config kaydetme hatası: {e}")

    def setup_ui(self):
        """Modern sekme tabanlı arayüz"""
        # Ana container
        main_container = tb.Frame(self.root)
        main_container.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Sekme notebook
        self.notebook = tb.Notebook(main_container, bootstyle="dark")
        self.notebook.pack(fill=BOTH, expand=True)
        
        # Sekmeler
        self.dashboard_tab = tb.Frame(self.notebook)
        self.stats_tab = tb.Frame(self.notebook)
        self.signals_tab = tb.Frame(self.notebook)
        self.logs_tab = tb.Frame(self.notebook)
        self.settings_tab = tb.Frame(self.notebook)
        self.filters_tab = tb.Frame(self.notebook) # YENİ FİLTRE SEKMESİ
        
        self.notebook.add(self.dashboard_tab, text="📊 Dashboard")
        self.notebook.add(self.stats_tab, text="📈 İstatistikler")
        self.notebook.add(self.signals_tab, text="🔥 Sinyaller")
        self.notebook.add(self.logs_tab, text="📜 Loglar")
        self.notebook.add(self.settings_tab, text="⚙️ Ayarlar")
        self.notebook.add(self.filters_tab, text="🔬 Filtre Ayarları")
        
        # YENİ STRATEJİ SEKMESİ
        self.strategy_tab = tb.Frame(self.notebook)
        self.notebook.add(self.strategy_tab, text="📈 Strateji & TP/SL")
        
        # 5. Tab: Akıllı Öğrenme (Smart Learning)
        self.tab_smart = tb.Frame(self.notebook)
        self.notebook.add(self.tab_smart, text="🧠 Akıllı Öğrenme")
        self._create_smart_learning_tab()
        
        # YENİ ANALİZ SEKMESİ
        self.analysis_tab = tb.Frame(self.notebook)
        self.notebook.add(self.analysis_tab, text="🧠 Yapay Zeka Analizi")
        
        # Sekme içeriklerini oluştur
        self.setup_dashboard()
        self.setup_statistics()
        self.setup_signals()
        self.setup_logs_tab()
        self.setup_settings()
        self.setup_filter_settings()
        self.setup_strategy_settings()
        self.setup_analysis_tab() # YENİ ANALİZ SEKMESİ

    def setup_analysis_tab(self):
        """Gelişmiş Yapay Zeka Analiz Sekmesi"""
        # Ana scrollable frame
        canvas = tb.Canvas(self.analysis_tab, bg='#2b2b2b', highlightthickness=0)
        scrollbar = tb.Scrollbar(self.analysis_tab, orient="vertical", command=canvas.yview)
        scroll_container = tb.Frame(canvas)

        scroll_container.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas_frame = canvas.create_window((0, 0), window=scroll_container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=LEFT, fill=BOTH, expand=True, padx=(10, 0), pady=10)
        scrollbar.pack(side=RIGHT, fill=Y, pady=10, padx=(0, 10))
        
        # Frame genişliğini canvas'a eşitle
        def configure_frame_width(event):
            canvas.itemconfig(canvas_frame, width=event.width)
        canvas.bind('<Configure>', configure_frame_width)
        
        # === BÖLÜM 1: Özet Başlık ===
        header_frame = tb.Frame(scroll_container)
        header_frame.pack(fill=X, pady=(0, 10))
        
        header_label = tb.Label(header_frame, text="🧠 Detaylı İndikatör Performans Analizi", 
                                font=('Segoe UI', 16, 'bold'))
        header_label.pack()
        
        info_label = tb.Label(header_frame, text="Minimum 10 kapalı işlem gerekli. Analiz için 'Yenile' butonuna basın.",
                             font=('Segoe UI', 9), foreground='gray')
        info_label.pack()
        
        # === BÖLÜM 2: İndikatör Aralık Tabloları ===
        tables_frame = tb.Frame(scroll_container)
        tables_frame.pack(fill=BOTH, expand=True, pady=10)
        
        # Sol kolon - RSI ve Stoch
        left_col = tb.Frame(tables_frame)
        left_col.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 5))
        
        # RSI Tablosu
        rsi_frame = tb.Labelframe(left_col, text="📊 RSI Aralık Performansı", bootstyle="warning")
        rsi_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        rsi_cols = ('Aralık', 'İşlem', 'Win Rate', 'Ort PnL')
        self.rsi_tree = ttk.Treeview(rsi_frame, columns=rsi_cols, show='headings', height=4)
        for col in rsi_cols:
            self.rsi_tree.heading(col, text=col)
            self.rsi_tree.column(col, width=70)
        self.rsi_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Stochastic K Tablosu
        stoch_frame = tb.Labelframe(left_col, text="📊 Stochastic K Performansı", bootstyle="info")
        stoch_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        self.stoch_tree = ttk.Treeview(stoch_frame, columns=rsi_cols, show='headings', height=5)
        for col in rsi_cols:
            self.stoch_tree.heading(col, text=col)
            self.stoch_tree.column(col, width=70)
        self.stoch_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # EMA12 Mesafe Tablosu
        ema_frame = tb.Labelframe(left_col, text="📊 EMA12 Mesafe Performansı", bootstyle="success")
        ema_frame.pack(fill=BOTH, expand=True)
        
        self.ema_tree = ttk.Treeview(ema_frame, columns=rsi_cols, show='headings', height=5)
        for col in rsi_cols:
            self.ema_tree.heading(col, text=col)
            self.ema_tree.column(col, width=70)
        self.ema_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Sağ kolon - Top/Worst Conditions + Optimizasyon
        right_col = tb.Frame(tables_frame)
        right_col.pack(side=RIGHT, fill=BOTH, expand=True, padx=(5, 0))
        
        # Top Conditions
        top_frame = tb.Labelframe(right_col, text="🏆 En Kazandıran Koşullar (Top 5)", bootstyle="success")
        top_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        top_cols = ('Koşul', 'İşlem', 'Win %')
        self.top_tree = ttk.Treeview(top_frame, columns=top_cols, show='headings', height=5)
        self.top_tree.heading('Koşul', text='Koşul')
        self.top_tree.heading('İşlem', text='İşlem')
        self.top_tree.heading('Win %', text='Win %')
        self.top_tree.column('Koşul', width=150)
        self.top_tree.column('İşlem', width=50)
        self.top_tree.column('Win %', width=60)
        self.top_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Worst Conditions
        worst_frame = tb.Labelframe(right_col, text="⚠️ En Kaybettiren Koşullar (Worst 5)", bootstyle="danger")
        worst_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        self.worst_tree = ttk.Treeview(worst_frame, columns=top_cols, show='headings', height=5)
        self.worst_tree.heading('Koşul', text='Koşul')
        self.worst_tree.heading('İşlem', text='İşlem')
        self.worst_tree.heading('Win %', text='Win %')
        self.worst_tree.column('Koşul', width=150)
        self.worst_tree.column('İşlem', width=50)
        self.worst_tree.column('Win %', width=60)
        self.worst_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Optimizasyon Önerileri Paneli
        opt_frame = tb.Labelframe(right_col, text="🎯 Önerilen Ayarlar (Analiz Bazlı)", bootstyle="primary")
        opt_frame.pack(fill=BOTH, expand=True)
        
        # Scrolled text for recommendations
        self.recommendations_text = scrolledtext.ScrolledText(opt_frame, height=6, wrap=tk.WORD,
                                                               bg='#1e1e1e', fg='white',
                                                               font=('Consolas', 9))
        self.recommendations_text.pack(fill=BOTH, expand=True, padx=5, pady=5)
        self.recommendations_text.insert('1.0', 'Henüz analiz yapılmadı. "Yenile" butonuna basın.')
        self.recommendations_text.config(state='disabled')
        
        # Apply Button
        apply_btn = tb.Button(opt_frame, text="✅ Bu Ayarları Uygula (config.json'u güncelle)",
                             command=self.apply_optimized_settings, bootstyle="success")
        apply_btn.pack(pady=5, padx=5, fill=X)
        
        # === BÖLÜM 3: Yenile Butonu ===
        refresh_frame = tb.Frame(scroll_container)
        refresh_frame.pack(fill=X, pady=20)
        
        refresh_btn = tb.Button(refresh_frame, text="🔄 Detaylı Analizi Yenile", 
                               command=self.refresh_detailed_analysis, bootstyle="info-outline",
                               width=30)
        refresh_btn.pack()
        
        # Durum mesajı
        self.analysis_status = tb.Label(refresh_frame, text="", font=('Segoe UI', 9))
        self.analysis_status.pack(pady=5)
        
    def refresh_detailed_analysis(self):
        """Detaylı indikatör analizini yenile"""
        try:
            self.analysis_status.config(text="⏳ Analiz yapılıyor...", foreground='yellow')
            self.analysis_tab.update_idletasks()  # Doğru widget referansı
            
            analytics = self.db.get_indicator_analytics()
            
            if 'error' in analytics:
                error_msg = analytics.get('error', 'Bilinmeyen hata')
                if 'Yetersiz veri' in error_msg:
                    self.analysis_status.config(
                        text=f"❌ {analytics['min_required']} işlem gerekli, {analytics['available']} mevcut",
                        foreground='red'
                    )
                else:
                    self.analysis_status.config(text=f"❌ Hata: {error_msg}", foreground='red')
                return
            
            # RSI Tablosunu güncelle
            for item in self.rsi_tree.get_children():
                self.rsi_tree.delete(item)
            for r in analytics.get('rsi_ranges', []):
                self.rsi_tree.insert('', 'end', values=(
                    r['range'], r['total'], f"%{r['win_rate']:.1f}", f"%{r['avg_pnl']:.2f}"
                ))
            
            # Stoch K Tablosunu güncelle
            for item in self.stoch_tree.get_children():
                self.stoch_tree.delete(item)
            for r in analytics.get('stoch_k_ranges', []):
                self.stoch_tree.insert('', 'end', values=(
                    r['range'], r['total'], f"%{r['win_rate']:.1f}", f"%{r['avg_pnl']:.2f}"
                ))
            
            # EMA Tablosunu güncelle
            for item in self.ema_tree.get_children():
                self.ema_tree.delete(item)
            for r in analytics.get('ema12_dist_ranges', []):
                self.ema_tree.insert('', 'end', values=(
                    r['range'], r['total'], f"%{r['win_rate']:.1f}", f"%{r['avg_pnl']:.2f}"
                ))
            
            # Top Conditions
            for item in self.top_tree.get_children():
                self.top_tree.delete(item)
            for c in analytics.get('top_conditions', []):
                self.top_tree.insert('', 'end', values=(
                    c['condition'], c['total'], f"%{c['win_rate']:.1f}"
                ))
            
            # Worst Conditions
            for item in self.worst_tree.get_children():
                self.worst_tree.delete(item)
            for c in analytics.get('worst_conditions', []):
                self.worst_tree.insert('', 'end', values=(
                    c['condition'], c['total'], f"%{c['win_rate']:.1f}"
                ))
            
            # Optimizasyon önerilerini göster
            recommendations = self.db.generate_optimal_config()
            self.recommendations_text.config(state='normal')
            self.recommendations_text.delete('1.0', tk.END)
            
            if 'error' in recommendations:
                self.recommendations_text.insert('1.0', f"Öneri oluşturulamadı: {recommendations['error']}")
            else:
                # === GELIŞMIŞ PROFESYONEL ANALİZ ===
                output = []
                
                # 1. FEATURE IMPORTANCE
                output.append("=" * 60)
                output.append("📊 İNDİKATÖR ÖNEM SIRALAMASI (Feature Importance)")
                output.append("=" * 60)
                
                importances = self.db.calculate_feature_importance()
                if importances:
                    for imp in importances[:6]:  # Top 6
                        # NaN kontrolü
                        abs_corr = imp['abs_correlation']
                        if np.isnan(abs_corr): abs_corr = 0.0
                        
                        stars = "⭐" * min(5, int(abs_corr * 10))
                        sig = "✅" if imp['significant'] else "⚠️"
                        output.append(f"{imp['rank']}. {stars} {imp['indicator'].upper():20s} Skor: {imp['importance_score']:.1f}% {sig}")
                    output.append(f"\n💡 EN ÖNEMLİ: {importances[0]['indicator'].upper()} (Win/loss'u en çok etkileyen)")
                else:
                    output.append("⚠️ Yetersiz veri: En az 10 kapalı işlem gerekli.")
                    output.append("   Bot çalıştıkça ve işlemler kapandıkça veri toplanacak.")
                
                output.append("")
                
                # 2. WINNER/LOSER PROFILES
                output.append("=" * 60)
                output.append("📈 KAZANAN vs KAYBEDEN PROFİL ANALİZİ")
                output.append("=" * 60)
                
                profiles_data = self.db.get_winner_loser_profiles()
                if 'error' not in profiles_data and profiles_data.get('profiles'):
                    profiles = profiles_data['profiles']
                    output.append(f"Kazanan İşlem: {profiles_data['winner_count']} | Kaybeden: {profiles_data['loser_count']}\n")
                    
                    # En iyi ayırıcı indikatörleri göster
                    sorted_profiles = sorted(profiles.items(), key=lambda x: x[1]['cohens_d'], reverse=True)
                    if sorted_profiles:
                        for key, prof in sorted_profiles[:3]:  # Top 3
                            sep_icon = {"EXCELLENT": "🟢", "HIGH": "🟡", "MEDIUM": "🟠", "LOW": "🔴"}
                            output.append(f"\n{key.upper()}:")
                            output.append(f"  Kazananlar: {prof['winner_mean']:.1f} ± {prof['winner_std']:.1f} [Q75: {prof['winner_q75']:.1f}]")
                            output.append(f"  Kaybedenler: {prof['loser_mean']:.1f} ± {prof['loser_std']:.1f}")
                            output.append(f"  P-Value: {prof['p_value']:.4f} | Effect Size: {prof['cohens_d']:.2f}")
                            output.append(f"  Ayırıcılık: {sep_icon.get(prof['separation_quality'], '⚪')} {prof['separation_quality']}")
                            
                            if prof['separation_quality'] in ['EXCELLENT', 'HIGH']:
                                output.append(f"  💡 ÖNERİ: MAX_{key.upper()} = {prof['winner_q75']:.0f}")
                    else:
                        output.append("İndikatör profilleri bulunamadı.")
                else:
                    error_msg = profiles_data.get('error', 'Bilinmeyen hata')
                    if 'Yetersiz' in error_msg:
                        output.append("⚠️ Yetersiz veri: En az 10 kapalı işlem gerekli.")
                        output.append(f"   Mevcut: {profiles_data.get('available', 0)} işlem")
                        output.append("   Bot çalışmaya devam ettikçe profil analizi aktif olacak.")
                    else:
                        output.append(f"⚠️ Profil analizi yapılamadı: {error_msg}")
                
                output.append("")
                
                # 3. PATTERN MINING
                output.append("=" * 60)
                output.append("🔍 EN KAZANDIRAN KOMBİNASYONLAR (Pattern Mining)")
                output.append("=" * 60)
                
                patterns = self.db.mine_winning_patterns(min_support=5, min_win_rate=0.75)
                if patterns:
                    for i, p in enumerate(patterns[:5], 1):  # Top 5
                        output.append(f"\n{i}. {p['pattern']}")
                        output.append(f"   → %{p['win_rate']:.1f} Win Rate ({p['wins']}/{p['support']} işlem)")
                        output.append(f"   → Lift: {p['lift']:.2f}x (Baseline'dan {(p['lift']-1)*100:.0f}% daha iyi)")
                else:
                    output.append("Yeterli pattern bulunamadı (min 5 işlem, %75+ win rate).")
                
                output.append("")
                output.append("=" * 60)
                
                # 4. BACKTEST SIMULATION (What-If)
                if 'backtest' in recommendations:
                    bt = recommendations['backtest']
                    output.append("🔮 BACKTEST SIMULATOR (What-If Analizi)")
                    output.append("=" * 60)
                    
                    imp = bt['improvement']
                    sim = bt['simulation']
                    base = bt['baseline']
                    
                    output.append(f"Mevcut Durum: {base['total_trades']} işlem, %{base['win_rate']} Win, ${base['total_pnl']} PnL")
                    output.append(f"Önerilenler : {sim['total_trades']} işlem, %{sim['win_rate']} Win, ${sim['total_pnl']} PnL")
                    
                    # Değişim okları
                    wr_arrow = "↗️" if imp['win_rate_change'] > 0 else "↘️"
                    pnl_arrow = "↗️" if imp['pnl_change'] > 0 else "↘️"
                    
                    output.append(f"\nSONUÇ: Win Rate {wr_arrow} %{imp['win_rate_change']:+.1f} | PnL {pnl_arrow} ${imp['pnl_change']:+.2f}")
                    output.append(f"       İşlem Sayısı: %{imp['trade_reduction_pct']:.1f} azalır (Daha az ama öz!)")
                    output.append("")
                    output.append("=" * 60)

                # 5. ZAMAN ANALİZİ
                if 'time_analysis' in recommendations:
                    ta = recommendations['time_analysis']
                    output.append("⏰ ZAMAN ANALİZİ (En İyi Saatler)")
                    output.append("=" * 60)
                    
                    if ta['best_hours']:
                        output.append(f"🏆 En İyi Saatler: {', '.join(ta['best_hours'])}")
                    
                    output.append("\nSeans Performansı:")
                    for sess in ta['sessions']:
                        if sess['total'] > 0:
                            output.append(f"• {sess['session']}: %{sess['win_rate']} Win ({sess['total']} işlem)")
                    
                    output.append("")
                    output.append("=" * 60)

                # 6. STANDART ÖNERİLER
                conf_icons = {'low': '⚠️', 'medium': '✓', 'high': '✅'}
                conf_level = recommendations.get('confidence_level', 'medium')
                output.append(f"\n{conf_icons[conf_level]} Güven Seviyesi: {conf_level.upper()}\n")
                output.append("STANDART ÖNERİLER:")
                
                reasoning_text = "\n".join(f"• {r}" for r in recommendations.get('reasoning', []))
                if not reasoning_text:
                    reasoning_text = "Yeterli veri yok."
                output.append(reasoning_text)
                
                full_text = "\n".join(output)
                self.recommendations_text.insert('1.0', full_text)
            
            self.recommendations_text.config(state='disabled')
            
            self.analysis_status.config(
                text=f"✅ Profesyonel analiz tamamlandı ({analytics['total_trades']} işlem)",
                foreground='green'
            )
            
        except Exception as e:
            logging.error(f"Detaylı analiz hatası: {e}")
            self.analysis_status.config(text=f"❌ Hata: {str(e)}", foreground='red')

    def _create_smart_learning_tab(self):
        """Akıllı Öğrenme Sekmesi - Tüm AI Sistemleri Entegre"""
        # Üst Panel: Durum ve Kontrol
        top_frame = ttk.Frame(self.tab_smart, padding=10)
        top_frame.pack(fill="x")
        
        # Sol: Durum Bilgileri
        status_frame = ttk.LabelFrame(top_frame, text="🧠 AI Sistemleri Durumu", padding=10)
        status_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        # God Mode Brain Durumu
        self.lbl_god_mode = ttk.Label(status_frame, text="🧠 God Mode Brain: Yükleniyor...", font=("Segoe UI", 10))
        self.lbl_god_mode.pack(anchor="w")
        
        # Ultra Fast Brain Durumu
        self.lbl_ultra_brain = ttk.Label(status_frame, text="⚡ Ultra Fast Brain: Yükleniyor...", font=("Segoe UI", 10))
        self.lbl_ultra_brain.pack(anchor="w")
        
        # Eski Reinforcement Learner
        self.lbl_rl_status = ttk.Label(status_frame, text="🧬 Neuro-Evolution: Aktif", font=("Segoe UI", 10))
        self.lbl_rl_status.pack(anchor="w")
        
        ttk.Separator(status_frame, orient="horizontal").pack(fill="x", pady=5)
        
        self.lbl_next_run = ttk.Label(status_frame, text="Sonraki Analiz: Başlatılıyor...", font=("Segoe UI", 10))
        self.lbl_next_run.pack(anchor="w")
        
        self.lbl_last_run = ttk.Label(status_frame, text="Son Çalışma: Henüz yok", font=("Segoe UI", 10))
        self.lbl_last_run.pack(anchor="w")
        
        # Sağ: Aksiyon Butonu
        action_frame = ttk.Frame(top_frame)
        action_frame.pack(side="right", fill="y")
        
        btn_run_now = ttk.Button(action_frame, text="⚡ TÜM AI SİSTEMLERİNİ ANALİZ ET", 
                               command=self._manual_run_optimizer, style="Accent.TButton")
        btn_run_now.pack(pady=5, padx=10, ipady=2, fill="x")

        self.btn_toggle_learning = ttk.Button(action_frame, text="⏸️ ÖĞRENMEYİ DURDUR", 
                               command=self._toggle_smart_learning, bootstyle="warning")
        self.btn_toggle_learning.pack(pady=5, padx=10, ipady=2, fill="x")

        btn_reset_filters = ttk.Button(action_frame, text="🔄 FİLTRELERİ SIFIRLA (Gevşet)", 
                               command=self._reset_filters_loose, bootstyle="secondary")
        btn_reset_filters.pack(pady=5, padx=10, ipady=2, fill="x")
        
        # --- FREQAI CONTROLS ---
        ttk.Separator(action_frame, orient="horizontal").pack(fill="x", pady=10)
        
        btn_force_freqai = ttk.Button(action_frame, text="🚀 FREQAI MANUEL EĞİTİM (Force Train)", 
                               command=self._force_freqai_train, bootstyle="danger")
        btn_force_freqai.pack(pady=5, padx=10, ipady=5, fill="x")
        
        # FreqAI Status
        self.lbl_freqai_status = ttk.Label(status_frame, text="🧠 FreqAI Modelleri: Kontrol ediliyor...", font=("Segoe UI", 10))
        self.lbl_freqai_status.pack(anchor="w", pady=(10, 0))
        
        # Alt Panel: Log Konsolu
        log_frame = ttk.LabelFrame(self.tab_smart, text="📊 AI Öğrenme Günlüğü", padding=10)
        log_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.txt_smart_log = scrolledtext.ScrolledText(log_frame, height=15, state='disabled', 
                                                     font=("Consolas", 9), bg="#1e1e1e", fg="#dcdcdc")
        self.txt_smart_log.pack(fill="both", expand=True)
        
        # Log Queue Handler
        self.smart_log_queue = queue.Queue()
        
        # İlk AI durumu güncelleme (biraz gecikmeyle)
        self.root.after(2000, self._refresh_ai_status)
    
    def _refresh_ai_status(self):
        """Tüm AI sistemlerinin durumunu güncelle"""
        try:
            # God Mode Brain Status
            try:
                from god_mode_brain import get_brain
                god_brain = get_brain()
                stats = god_brain.get_direction_stats()
                cycles = god_brain.memory.get('total_learning_cycles', 0)
                buy_wr = stats['BUY']['win_rate']
                sell_wr = stats['SELL']['win_rate']
                self.lbl_god_mode.config(
                    text=f"🧠 God Mode Brain: {cycles} cycle | BUY: %{buy_wr:.0f} | SELL: %{sell_wr:.0f}",
                    foreground="#00ff00" if buy_wr > 60 else "#ffaa00"
                )
            except Exception as e:
                self.lbl_god_mode.config(text=f"🧠 God Mode Brain: Hata - {str(e)[:30]}", foreground="#ff5555")
            
            # Nexus AI Status - Config ile başlat
            try:
                from nexus_ai import get_nexus_ai
                nexus_config = self.config.get('nexus_config', {})
                nexus_ai = get_nexus_ai(nexus_config)
                # Sadece başlatmak yeterli, singleton olduğu için her yer erişebilir
                ai_stats = nexus_ai.get_stats()
            except Exception as e:
                self.log_smart(f"Nexus AI init error: {e}")

            # Ultra Fast Brain Status
            try:
                from ultra_fast_brain import get_ultra_brain
                ultra_brain = get_ultra_brain()
                patterns = len(ultra_brain.hasher.pattern_stats)
                arms = len(ultra_brain.thompson.arms)
                buy_wr = ultra_brain.tracker.get_recent_win_rate('BUY') * 100
                sell_wr = ultra_brain.tracker.get_recent_win_rate('SELL') * 100
                self.lbl_ultra_brain.config(
                    text=f"⚡ Ultra Brain: {patterns} pattern | {arms} arm | BUY: %{buy_wr:.0f} | SELL: %{sell_wr:.0f}",
                    foreground="#00ff00" if buy_wr > 60 else "#ffaa00"
                )
            except Exception as e:
                self.lbl_ultra_brain.config(text=f"⚡ Ultra Brain: Hata - {str(e)[:30]}", foreground="#ff5555")
            
            # RL Status
            smart_learning = self.config.get('enabled_features', {}).get('SMART_LEARNING_ENABLED', True)
            self.lbl_rl_status.config(
                text=f"🧬 Neuro-Evolution: {'Aktif ✅' if smart_learning else 'Durduruldu ⛔'}",
                foreground="#00ff00" if smart_learning else "#ff5555"
            )
            
            # FreqAI Status
            models_dir = "user_data/models/freqai_retrain"
            if os.path.exists(models_dir):
                files = [f for f in os.listdir(models_dir) if f.endswith("_model.pkl")]
                if files:
                    fresh_count = 0
                    stale_count = 0
                    for f in files:
                        path = os.path.join(models_dir, f)
                        age = (datetime.datetime.now() - datetime.datetime.fromtimestamp(os.path.getmtime(path))).total_seconds() / 3600
                        if age < 1: fresh_count += 1
                        else: stale_count += 1
                    
                    status_text = f"🧠 FreqAI Modelleri: {len(files)} Aktif | {fresh_count} Taze 🟢 | {stale_count} Eski 🟡"
                    self.lbl_freqai_status.config(text=status_text, foreground="#00ff00" if fresh_count > 0 else "#ffaa00")
                else:
                    self.lbl_freqai_status.config(text="🧠 FreqAI Modelleri: Model Yok (Eğitim Bekleniyor)", foreground="#ff5555")
            else:
                self.lbl_freqai_status.config(text="🧠 FreqAI Modelleri: Klasör Bulunamadı", foreground="#ff5555")

            self.log_smart("🔃 AI sistemleri durumu güncellendi.")
            
        except Exception as e:
            self.log_smart(f"❌ AI durum güncelleme hatası: {e}")

    def _force_freqai_train(self):
        """FreqAI Manuel Eğitim Tetikleyicisi"""
        if messagebox.askyesno("Onay", "FreqAI modelleri sıfırdan eğitilecek. Bu işlem CPU gücü gerektirir.\nDevam edilsin mi?"):
            try:
                with open("freqai_retrain_trigger.flag", "w") as f:
                    f.write("trigger")
                self.log_smart("🚀 FreqAI Manuel Eğitim tetiklendi! Arka planda başlıyor...")
                messagebox.showinfo("Başarılı", "Eğitim komutu gönderildi. Logları takip edin.")
            except Exception as e:
                self.log_smart(f"❌ Tetikleme hatası: {e}")
        
    def _manual_run_optimizer(self):
        """Manuel olarak optimizasyonu tetikler"""
        if messagebox.askyesno("Onay", "Analiz şimdi başlatılsın mı?\nBu işlem birkaç saniye sürebilir."):
            self.log_smart("⚡ Manuel analiz başlatılıyor...")
            threading.Thread(target=self._run_optimizer_task, daemon=True).start()

    def _toggle_smart_learning(self):
        """Smart Learning'i aç/kapat"""
        current_state = self.config.get('enabled_features', {}).get('SMART_LEARNING_ENABLED', True)
        new_state = not current_state
        
        self.config['enabled_features']['SMART_LEARNING_ENABLED'] = new_state
        self.save_config()
        
        if new_state:
            self.btn_toggle_learning.config(text="⏸️ ÖĞRENMEYİ DURDUR", bootstyle="warning")
            self.log_smart("🟢 Akıllı Öğrenme AKTİF edildi.")
        else:
            self.btn_toggle_learning.config(text="▶️ ÖĞRENMEYİ BAŞLAT", bootstyle="success")
            self.log_smart("🔴 Akıllı Öğrenme DURDURULDU.")

    def _reset_filters_loose(self):
        """Filtreleri gevşet (Öğrenme için başlangıç noktası)"""
        if not messagebox.askyesno("Onay", "Tüm filtreler gevşetilecek ve öğrenme süreci sıfırdan başlayacak.\nEmin misiniz?"):
            return
            
        loose_filters = {
            "MIN_CONFIDENCE_HIGH": 0.50,
            "MIN_CONFIDENCE_MEDIUM": 0.40,
            "MIN_CONFIDENCE_LOW": 0.35,
            "MAX_STOCH_K": 90.0,
            "MAX_STOCH_D": 90.0,
            "MIN_STOCH_RSI_K": 5.0,
            "MAX_STOCH_RSI_K": 95.0,
            "MIN_PRICE_CHANGE_5M": -5.0,
            "MAX_PRICE_CHANGE_5M": 5.0,
            "MIN_DIST_TO_RES": 0.5,
            "MAX_DIST_TO_RES": 20.0,
            "MIN_DIST_TO_SUP": 0.5,
            "MAX_ATR_PERCENT": 5.0,
            "MAX_BB_WIDTH": 10.0,
            "RSI_OVERBOUGHT": 90,
            "RSI_OVERSOLD": 10,
            "MIN_BTC_CORR": 0.0,
            "MAX_BTC_CORR": 1.0,
            "MIN_TREND_STRENGTH": 0.0,
            "MAX_TREND_STRENGTH": 100.0,
            "MAX_WILLR_14": 0.0,
            "MAX_CCI_14": 100.0,
            "MAX_EMA12_DIST": 5.0,
            "MAX_EMA50_DIST": 5.0
        }
        
        # Mevcut filtreleri güncelle ama TP/SL ayarlarını koru
        for k, v in loose_filters.items():
            self.config['filters'][k] = v
            
        self.save_config()
        self.log_smart("🔄 Filtreler GEVŞETİLDİ. Öğrenme süreci başlıyor...")
        self.reload_config_and_ui()

    def _run_optimizer_task(self):
        """Tüm AI sistemlerini çalıştır ve analiz et"""
        try:
            # Smart Learning kapalıysa çalıştırma
            if not self.config.get('enabled_features', {}).get('SMART_LEARNING_ENABLED', True):
                self.log_smart("⚠️ Smart Learning kapalı. Analiz yapılmadı.")
                return

            self.log_smart("")
            self.log_smart("╔" + "═" * 58 + "╗")
            self.log_smart("║  🤖 YAPAY ZEKA ÖĞRENMESİ BAŞLIYOR                         ║")
            self.log_smart("║  Bot geçmiş işlemlerden ders çıkarıyor...                 ║")
            self.log_smart("╚" + "═" * 58 + "╝")
            self.log_smart("")
            
            # 1. GOD MODE BRAIN - Derin Öğrenme (Groq Batch)
            try:
                from god_mode_brain import get_brain
                god_brain = get_brain()
                
                self.log_smart("🧠 God Mode: Veritabanı ve Groq Analizi başlatılıyor...")
                
                # Async methodu thread içinde çalıştır
                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(god_brain.perform_deep_learning_analysis())
                loop.close()
                
                if result.get('status') == 'error':
                    self.log_smart(f"❌ Analiz Hatası: {result.get('message')}")
                else:
                    summary = result.get('analysis_summary', 'Özet yok')
                    changes = result.get('suggested_changes', {})
                    reasoning = result.get('reasoning', '')
                    
                    self.log_smart("┌─────────────────────────────────────────────────────────┐")
                    self.log_smart("│ 🧠 GOD MODE BRAIN - DERİN ANALİZ RAPORU                  │")
                    self.log_smart("├─────────────────────────────────────────────────────────┤")
                    self.log_smart(f"│ 📝 ÖZET: {summary[:40]}...                                │")
                    self.log_smart("│                                                           │")
                    self.log_smart("│ 🔧 YAPILAN DEĞİŞİKLİKLER:                                │")
                    if changes:
                        for k, v in changes.items():
                            self.log_smart(f"│    • {k}: {v}                                   │")
                    else:
                        self.log_smart("│    • Değişiklik gerekmedi (Mevcut ayarlar optimal)       │")
                    self.log_smart("│                                                           │")
                    self.log_smart("│ 💡 NEDEN:                                                │")
                    self.log_smart(f"│    {reasoning[:50]}...                                    │")
                    self.log_smart("└─────────────────────────────────────────────────────────┘")
                
                # İstatistikleri güncelle
                stats = god_brain.get_direction_stats()
                self.log_smart(f"📊 GÜNCEL İSTATİSTİKLER: BUY WinRate %{stats['BUY']['win_rate']:.1f} | SELL WinRate %{stats['SELL']['win_rate']:.1f}")
                
            except Exception as e:
                self.log_smart(f"❌ God Mode Brain hatası: {e}")
                import traceback
                traceback.print_exc()
            
            # 2. ULTRA FAST BRAIN - Pattern ve Thompson Sampling
            try:
                from ultra_fast_brain import get_ultra_brain
                ultra_brain = get_ultra_brain()
                
                # Veritabanından öğren
                learned = ultra_brain.learn_from_database()
                
                patterns = len(ultra_brain.hasher.pattern_stats)
                arms = len(ultra_brain.thompson.arms)
                buy_wr = ultra_brain.tracker.get_recent_win_rate('BUY') * 100
                sell_wr = ultra_brain.tracker.get_recent_win_rate('SELL') * 100
                momentum = ultra_brain.tracker.get_momentum('ALL')
                streak = ultra_brain.tracker.get_streak('ALL')
                
                self.log_smart("┌─────────────────────────────────────────────────────────┐")
                self.log_smart("│ ⚡ ULTRA FAST BRAIN - Hızlı Karar Sistemi                │")
                self.log_smart("├─────────────────────────────────────────────────────────┤")
                self.log_smart(f"│ 🧩 Öğrenilen Pattern Sayısı: {patterns}                         │")
                self.log_smart("│    (Pattern = RSI, Stoch, Trend gibi gösterge           │")
                self.log_smart("│     kombinasyonları. Hangi durumda kar/zarar oldu?)     │")
                self.log_smart("│                                                           │")
                self.log_smart(f"│ 🎰 Thompson Sampling Arms: {arms}                            │")
                self.log_smart("│    (Her arm = bir karar seçeneği. Hangisi daha karlı?)  │")
                self.log_smart("│                                                           │")
                self.log_smart("│ 📊 SON 30 İŞLEM ANALİZİ:                                 │")
                self.log_smart(f"│    • BUY Win Rate: %{buy_wr:.1f}                                 │")
                self.log_smart(f"│    • SELL Win Rate: %{sell_wr:.1f}                                │")
                momentum_desc = "(📈 Yukarı, iyi!)" if momentum > 0.2 else "(📉 Düşüş, dikkat!)" if momentum < -0.2 else "(➡️ Yatay)"
                self.log_smart(f"│    • Momentum: {momentum:+.2f} {momentum_desc}                  │")
                streak_desc = f"(🔥 {streak} kazanç!)" if streak > 0 else f"(❄️ {abs(streak)} kayıp)" if streak < 0 else "(Seri yok)"
                self.log_smart(f"│    • Seri: {streak:+d} işlem {streak_desc}                       │")
                self.log_smart("└─────────────────────────────────────────────────────────┘")
                self.log_smart("")
                
                # NE YAPACAK?
                self.log_smart("📝 ULTRA BRAIN NE YAPACAK?")
                self.log_smart("   → Her sinyal geldiğinde pattern'e bakar")
                self.log_smart("   → Bu pattern daha önce kazandırmış mı? Kaybettirmiş mi?")
                self.log_smart("   → Kazandıran pattern → Büyük pozisyon (1.5-2x)")
                self.log_smart("   → Kaybettiren pattern → Küçük pozisyon (0.5-1x)")
                self.log_smart("   → SİNYAL REDDETMEZ! Sadece pozisyon boyutunu ayarlar.")
                self.log_smart("")
                
            except Exception as e:
                self.log_smart(f"❌ Ultra Brain hatası: {e}")
            
            # 3. NEURO-EVOLUTION (Eski sistem)
            try:
                results = analyze_and_optimize()
                self.log_smart("┌─────────────────────────────────────────────────────────┐")
                self.log_smart("│ 🧬 NEURO-EVOLUTION - Eski Öğrenme Sistemi               │")
                self.log_smart("├─────────────────────────────────────────────────────────┤")
                if results and isinstance(results, list):
                    for msg in results:
                        self.log_smart(f"│    • {msg:<51} │")
                self.log_smart("└─────────────────────────────────────────────────────────┘")
            except Exception as e:
                self.log_smart(f"❌ Neuro-Evolution hatası: {e}")
            
            self.log_smart("")
            self.log_smart("╔" + "═" * 58 + "╗")
            self.log_smart("║  ✅ ÖĞRENME TAMAMLANDI!                                   ║")
            self.log_smart("║                                                            ║")
            self.log_smart("║  Bot artık daha akıllı:                                   ║")
            self.log_smart("║  • Kötü sinyalleri filtreleyecek                          ║")
            self.log_smart("║  • İyi pattern'lerde büyük pozisyon alacak                ║")
            self.log_smart("║  • Sürekli öğrenmeye devam edecek                         ║")
            self.log_smart("╚" + "═" * 58 + "╝")
            self.log_smart("")
            
            # UI güncelle
            self.root.after(0, lambda: self.lbl_last_run.config(text=f"Son Çalışma: {datetime.datetime.now().strftime('%H:%M:%S')}"))
            self.root.after(0, self._refresh_ai_status)
            
        except Exception as e:
            self.log_smart(f"❌ Hata: {str(e)}")

    def log_smart(self, message):
        """Smart Learning loguna ekle"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        full_msg = f"[{timestamp}] {message}\n"
        
        def _append():
            self.txt_smart_log.config(state='normal')
            self.txt_smart_log.insert('end', full_msg)
            self.txt_smart_log.see('end')
            self.txt_smart_log.config(state='disabled')
            
        self.root.after(0, _append)
    
    def apply_optimized_settings(self):
        """Optimize edilen ayarları config.json'a uygula"""
        try:
            # Önce onay al
            response = messagebox.askyesno(
                "Ayarları Uygula",
                "Önerilen ayarlar config.json'a uygulanacak.\n\n"
                "Mevcut config yedeklenecek.\n\n"
                "Devam edilsin mi?"
            )
            
            if not response:
                return
            
            recommendations = self.db.generate_optimal_config()
            
            if 'error' in recommendations:
                messagebox.showerror("Hata", f"Öneri oluşturulamadı: {recommendations['error']}")
                return
            
            if not recommendations.get('filters'):
                messagebox.showwarning("Uyarı", "Uygulanacak ayar önerisi bulunamadı.")
                return
            
            # 1. Backup oluştur
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f'config.json.backup_{timestamp}'
            shutil.copy('config.json', backup_path)
            
            # 2. config.json'u güncelle
            with open('config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Filters güncelle
            if 'filters' not in config:
                config['filters'] = {}
            config['filters'].update(recommendations['filters'])
            
            # Confidence güncelle (eğer varsa)
            if 'MIN_CONFIDENCE' in recommendations['filters']:
                if 'trading' not in config:
                    config['trading'] = {}
                config['trading']['min_confidence'] = recommendations['filters']['MIN_CONFIDENCE']
            
            # Kaydet
            with open('config.json', 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            
            # 3. Config'i yeniden yükle ve UI'ı güncelle
            self.reload_config_and_ui()
            
            # 4. Kullanıcıya bildir
            reasoning_text = "\n".join(recommendations.get('reasoning', []))
            messagebox.showinfo(
                "Başarılı ✅",
                f"Ayarlar uygulandı ve UI güncellendi!\n\n"
                f"Yedek: {backup_path}\n\n"
                f"UYGULANAN DEĞİŞİKLİKLER:\n{reasoning_text}\n\n"
                f"✅ UI'da değişiklikleri görebilirsiniz!\n"
                f"⚠️ Backend için botu yeniden başlatmanız önerilir."
            )
            
        except Exception as e:
            logging.error(f"Ayar uygulama hatası: {e}")
            messagebox.showerror("Hata", f"Ayarlar uygulanamadı:\n{str(e)}")
    
    def reload_config_and_ui(self):
        """Config.json'u yeniden yükle ve tüm UI widget'larını güncelle"""
        try:
            # 1. Config'i yeniden yükle
            with open('config.json', 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            
            # 2. Filtre widget'larını güncelle
            for key, (var, var_type) in self.filter_widgets.items():
                new_value = self.config.get('filters', {}).get(key)
                if new_value is not None:
                    try:
                        var.set(new_value)
                    except:
                        pass
            
            # 3. Feature toggle'larını güncelle
            for key, var in self.feature_vars.items():
                new_value = self.config.get('enabled_features', {}).get(key)
                if new_value is not None:
                    try:
                        var.set(new_value)
                    except:
                        pass
            
            logging.info("Config ve UI başarıyla yenilendi")
            
        except Exception as e:
            logging.error(f"Config reload hatası: {e}")

    def refresh_analysis(self):
        """Analiz verilerini yenile"""
        try:
            data = self.db.get_detailed_analytics()
            if not data: return
            
            # 1. Kartları Güncelle
            regime_stats = data.get('regime_stats', [])
            if regime_stats:
                best_regime = max(regime_stats, key=lambda x: x['win_rate'])
                self.analysis_cards['best_regime'].config(text=f"{best_regime['regime']} (%{best_regime['win_rate']:.1f})")
            
            top_coins = data.get('top_coins', [])
            if top_coins:
                best_coin = top_coins[0]
                self.analysis_cards['best_coin'].config(text=f"{best_coin['symbol']} ({best_coin['total']} İşlem)")
            
            # 2. Regime Grafiği
            self.regime_ax.clear()
            if regime_stats:
                regimes = [r['regime'] for r in regime_stats]
                win_rates = [r['win_rate'] for r in regime_stats]
                colors = ['#28a745' if wr > 50 else '#dc3545' for wr in win_rates]
                
                self.regime_ax.bar(regimes, win_rates, color=colors, alpha=0.7)
                self.regime_ax.set_ylabel('Win Rate (%)', color='white')
                self.regime_ax.set_title('Rejime Göre Başarı', color='white')
                self.regime_ax.grid(True, alpha=0.2)
                
                # Değerleri yaz
                for i, v in enumerate(win_rates):
                    self.regime_ax.text(i, v + 1, f"%{v:.1f}", ha='center', color='white')
            
            self.regime_canvas.draw()
            
            # 3. Confidence Grafiği
            self.conf_ax.clear()
            conf_stats = data.get('confidence_stats', [])
            if conf_stats:
                ranges = [c['range'] for c in conf_stats]
                rates = [c['win_rate'] for c in conf_stats]
                
                self.conf_ax.plot(ranges, rates, marker='o', color='#17a2b8', linewidth=2)
                self.conf_ax.fill_between(ranges, rates, alpha=0.2, color='#17a2b8')
                self.conf_ax.set_ylabel('Win Rate (%)', color='white')
                self.conf_ax.set_title('Güven Seviyesine Göre Başarı', color='white')
                self.conf_ax.grid(True, alpha=0.2)
                
                for i, v in enumerate(rates):
                    self.conf_ax.text(i, v + 1, f"%{v:.1f}", ha='center', color='white')
            
            self.conf_canvas.draw()
            
        except Exception as e:
            logging.error(f"Analiz yenileme hatası: {e}")

    def setup_dashboard(self):
        """Dashboard sekmesi"""
        # Üst panel - Özet kartlar
        top_frame = tb.Frame(self.dashboard_tab)
        top_frame.pack(fill=X, padx=10, pady=10)
        
        self.summary_cards = {}
        metrics = [
            ('total', '💎 Toplam İşlem', 'info'),
            ('winrate', '🎯 Win Rate', 'success'),
            ('pnl', '💰 Toplam PnL', 'primary'),
            ('avg_pnl', '📊 Ortalama PnL', 'warning'),
            ('regime', '🌍 Piyasa Rejimi', 'danger')
        ]
        
        for i, (key, label, style) in enumerate(metrics):
            card = tb.Frame(top_frame, bootstyle=style, padding=15)
            card.grid(row=0, column=i, padx=5, sticky='nsew')
            top_frame.grid_columnconfigure(i, weight=1)
            
            title = tb.Label(card, text=label, font=('Segoe UI', 10, 'bold'), bootstyle=f"inverse-{style}")
            title.pack()
            
            value = tb.Label(card, text="0", font=('Segoe UI', 18, 'bold'), bootstyle=f"inverse-{style}")
            value.pack(pady=5)
            
            self.summary_cards[key] = value
        
        # Orta panel - Grafikler
        middle_frame = tb.Frame(self.dashboard_tab)
        middle_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # Sol grafik - Win Rate Trend
        left_chart_frame = tb.Labelframe(middle_frame, text="📈 Win Rate Trend (Son 7 Gün)", bootstyle="primary")
        left_chart_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 5))
        
        self.winrate_fig = Figure(figsize=(6, 4), facecolor='#2b2b2b')
        self.winrate_ax = self.winrate_fig.add_subplot(111, facecolor='#2b2b2b')
        self.winrate_ax.tick_params(colors='white')
        self.winrate_fig.patch.set_facecolor('#2b2b2b')
        self.winrate_canvas = FigureCanvasTkAgg(self.winrate_fig, left_chart_frame)
        self.winrate_canvas.get_tk_widget().pack(fill=BOTH, expand=True)
        
        # Sağ grafik - PnL Trend
        right_chart_frame = tb.Labelframe(middle_frame, text="💰 PnL Trend (Son 7 Gün)", bootstyle="success")
        right_chart_frame.pack(side=RIGHT, fill=BOTH, expand=True, padx=(5, 0))
        
        self.pnl_fig = Figure(figsize=(6, 4), facecolor='#2b2b2b')
        self.pnl_ax = self.pnl_fig.add_subplot(111, facecolor='#2b2b2b')
        self.pnl_ax.tick_params(colors='white')
        self.pnl_fig.patch.set_facecolor('#2b2b2b')
        self.pnl_canvas = FigureCanvasTkAgg(self.pnl_fig, right_chart_frame)
        self.pnl_canvas.get_tk_widget().pack(fill=BOTH, expand=True)
        
        # Alt panel - Saatlik performans
        bottom_frame = tb.Labelframe(self.dashboard_tab, text="🕐 Saatlik Performans", bootstyle="info")
        bottom_frame.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))
        
        self.hourly_fig = Figure(figsize=(12, 3), facecolor='#2b2b2b')
        self.hourly_ax = self.hourly_fig.add_subplot(111, facecolor='#2b2b2b')
        self.hourly_ax.tick_params(colors='white')
        self.hourly_fig.patch.set_facecolor('#2b2b2b')
        self.hourly_canvas = FigureCanvasTkAgg(self.hourly_fig, bottom_frame)
        self.hourly_canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=5, pady=5)

    def setup_statistics(self):
        """İstatistikler sekmesi"""
        # Sol panel - Detaylı istatistikler
        left_frame = tb.Frame(self.stats_tab)
        left_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=(10, 5), pady=10)
        
        # Öncelik bazlı istatistikler
        priority_frame = tb.Labelframe(left_frame, text="🎯 Öncelik Bazlı Performans", bootstyle="primary")
        priority_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        self.priority_tree = tb.Treeview(
            priority_frame,
            columns=('Priority', 'Total', 'Wins', 'Losses', 'WinRate', 'TotalPnL', 'AvgPnL'),
            show='headings',
            bootstyle="dark"
        )
        
        for col in ('Priority', 'Total', 'Wins', 'Losses', 'WinRate', 'TotalPnL', 'AvgPnL'):
            self.priority_tree.heading(col, text=col)
            self.priority_tree.column(col, width=100, anchor=CENTER)
        
        scrollbar1 = tb.Scrollbar(priority_frame, orient=VERTICAL, command=self.priority_tree.yview)
        scrollbar1.pack(side=RIGHT, fill=Y)
        self.priority_tree.configure(yscrollcommand=scrollbar1.set)
        self.priority_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Sağ panel - Grafikler
        right_frame = tb.Frame(self.stats_tab)
        right_frame.pack(side=RIGHT, fill=BOTH, expand=True, padx=(5, 10), pady=10)
        
        # Performans dağılımı
        dist_frame = tb.Labelframe(right_frame, text="📊 Performans Dağılımı", bootstyle="success")
        dist_frame.pack(fill=BOTH, expand=True, pady=(0, 10))
        
        self.dist_fig = Figure(figsize=(6, 4), facecolor='#2b2b2b')
        self.dist_ax = self.dist_fig.add_subplot(111, facecolor='#2b2b2b')
        self.dist_ax.tick_params(colors='white')
        self.dist_fig.patch.set_facecolor('#2b2b2b')
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, dist_frame)
        self.dist_canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=5, pady=5)
        
        # Sembol bazlı performans
        symbol_frame = tb.Labelframe(right_frame, text="🪙 En İyi Performans Gösteren Semboller", bootstyle="info")
        symbol_frame.pack(fill=BOTH, expand=True)
        
        self.symbol_tree = tb.Treeview(
            symbol_frame,
            columns=('Symbol', 'Total', 'Wins', 'WinRate', 'TotalPnL'),
            show='headings',
            bootstyle="dark"
        )
        
        for col in ('Symbol', 'Total', 'Wins', 'WinRate', 'TotalPnL'):
            self.symbol_tree.heading(col, text=col)
            self.symbol_tree.column(col, width=120, anchor=CENTER)
        
        scrollbar2 = tb.Scrollbar(symbol_frame, orient=VERTICAL, command=self.symbol_tree.yview)
        scrollbar2.pack(side=RIGHT, fill=Y)
        self.symbol_tree.configure(yscrollcommand=scrollbar2.set)
        self.symbol_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)

    def setup_signals(self):
            """Sinyaller sekmesi"""
            filter_frame = tb.Frame(self.signals_tab)
            filter_frame.pack(fill=X, padx=10, pady=10)
            
            tb.Label(filter_frame, text="Filtre:", font=('Segoe UI', 10)).pack(side=LEFT, padx=5)
            
            self.status_filter = tb.Combobox(filter_frame, values=['Tümü', 'OPEN', 'SUCCESS', 'FAILED'], 
                                             state='readonly', width=15)
            self.status_filter.set('Tümü')
            self.status_filter.pack(side=LEFT, padx=5)
            self.status_filter.bind('<<ComboboxSelected>>', lambda e: self.refresh_signals())
            
            self.priority_filter = tb.Combobox(filter_frame, values=['Tümü', 'HIGH', 'MEDIUM', 'LOW'], 
                                              state='readonly', width=15)
            self.priority_filter.set('Tümü')
            self.priority_filter.pack(side=LEFT, padx=5)
            self.priority_filter.bind('<<ComboboxSelected>>', lambda e: self.refresh_signals())
            
            refresh_btn = tb.Button(filter_frame, text="🔄 Yenile", command=self.refresh_signals, bootstyle="primary")
            refresh_btn.pack(side=LEFT, padx=10)
            
            signal_frame = tb.Labelframe(self.signals_tab, text="🔥 Tüm Sinyaller", bootstyle="warning")
            signal_frame.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))
            
            # YENİ SÜTUN YAPISI: 'Kapanış' EKLENDİ
            columns = ['ID', 'Sembol', 'Tip', 'Öncelik', 'Entry', 'Kapanış', 'TP', 'SL', 'Confidence', 'Quality', 'PnL%', 'Durum', 'Zaman']
            self.signal_tree = tb.Treeview(
                signal_frame, 
                columns=columns, 
                show='headings',
                bootstyle="dark"
            )
            
            # Sütun genişlikleri
            col_widths = [50, 80, 60, 70, 80, 80, 80, 80, 70, 60, 80, 120, 130]
            for col, width in zip(columns, col_widths):
                self.signal_tree.heading(col, text=col)
                self.signal_tree.column(col, width=width, anchor=CENTER)
            
            scrollbar = tb.Scrollbar(signal_frame, orient=VERTICAL, command=self.signal_tree.yview)
            scrollbar.pack(side=RIGHT, fill=Y)
            self.signal_tree.configure(yscrollcommand=scrollbar.set)
            self.signal_tree.pack(fill=BOTH, expand=True, padx=5, pady=5)
            
            self.signal_tree.tag_configure('OPEN', background='#2a2a2a')
            self.signal_tree.tag_configure('SUCCESS', background='#1a3a1a', foreground='#00ff00') 
            self.signal_tree.tag_configure('FAILED', background='#3a1a1a', foreground='#ff5555')
            self.signal_tree.tag_configure('POSITIVE', foreground='#00ff00')
            self.signal_tree.tag_configure('NEGATIVE', foreground='#ff0000')

    def setup_logs_tab(self):
        """Loglar sekmesini oluştur"""
        log_frame = tb.Labelframe(self.logs_tab, text="📜 Sistem Logları", bootstyle="info")
        log_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10, font=('Consolas', 9),
                                                  bg='#1a1a1a', fg='#cccccc', state='disabled', wrap='word')
        self.log_text.pack(fill=BOTH, expand=True, padx=5, pady=5)

    def setup_settings(self):
        """Ayarlar sekmesi"""
        # Telegram ayarları
        telegram_frame = tb.Labelframe(self.settings_tab, text="📱 Telegram Bot Ayarları", bootstyle="primary")
        telegram_frame.pack(fill=X, padx=10, pady=10)
        
        # Bot Token
        token_frame = tb.Frame(telegram_frame)
        token_frame.pack(fill=X, padx=10, pady=5)
        tb.Label(token_frame, text="Bot Token:", width=15, anchor='w').pack(side=LEFT)
        self.telegram_token = tb.Entry(token_frame, width=50, show="*")
        self.telegram_token.insert(0, self.config.get('telegram', {}).get('bot_token', ''))
        self.telegram_token.pack(side=LEFT, padx=5, fill=X, expand=True)
        
        # Chat ID
        chat_frame = tb.Frame(telegram_frame)
        chat_frame.pack(fill=X, padx=10, pady=5)
        tb.Label(chat_frame, text="Chat ID:", width=15, anchor='w').pack(side=LEFT)
        self.telegram_chat_id = tb.Entry(chat_frame, width=50)
        self.telegram_chat_id.insert(0, self.config.get('telegram', {}).get('chat_id', ''))
        self.telegram_chat_id.pack(side=LEFT, padx=5, fill=X, expand=True)
        
        # Telegram seçenekleri
        options_frame = tb.Frame(telegram_frame)
        options_frame.pack(fill=X, padx=10, pady=5)
        
        self.telegram_enabled = tb.BooleanVar(value=self.config.get('telegram', {}).get('enabled', False))
        tb.Checkbutton(options_frame, text="Telegram Bildirimlerini Etkinleştir", 
                      variable=self.telegram_enabled, bootstyle="primary-round-toggle").pack(anchor='w')
        
        self.send_signals = tb.BooleanVar(value=self.config.get('telegram', {}).get('send_signals', True))
        tb.Checkbutton(options_frame, text="Yeni sinyalleri gönder", 
                      variable=self.send_signals).pack(anchor='w', padx=20)
        
        self.send_results = tb.BooleanVar(value=self.config.get('telegram', {}).get('send_results', True))
        tb.Checkbutton(options_frame, text="İşlem sonuçlarını gönder", 
                      variable=self.send_results).pack(anchor='w', padx=20)
        
        self.send_reports = tb.BooleanVar(value=self.config.get('telegram', {}).get('send_reports', True))
        tb.Checkbutton(options_frame, text="Performans raporlarını gönder", 
                      variable=self.send_reports).pack(anchor='w', padx=20)
        
        # Kaydet butonu
        save_btn = tb.Button(telegram_frame, text="💾 Ayarları Kaydet", 
                            command=self.save_telegram_settings, bootstyle="success")
        save_btn.pack(pady=10)
        
        # Trading ayarları
        trading_frame = tb.Labelframe(self.settings_tab, text="⚙️ Trading Ayarları", bootstyle="info")
        trading_frame.pack(fill=X, padx=10, pady=10)
        
        # Min Confidence
        conf_frame = tb.Frame(trading_frame)
        conf_frame.pack(fill=X, padx=10, pady=5)
        tb.Label(conf_frame, text="Min Confidence:", width=15, anchor='w').pack(side=LEFT)
        self.min_confidence = tb.DoubleVar(value=self.config.get('trading', {}).get('min_confidence', 0.64))
        conf_spin = tb.Spinbox(conf_frame, from_=0.0, to=1.0, increment=0.01, 
                              textvariable=self.min_confidence, width=10)
        conf_spin.pack(side=LEFT, padx=5)
        
        # Max Open Positions
        pos_frame = tb.Frame(trading_frame)
        pos_frame.pack(fill=X, padx=10, pady=5)
        tb.Label(pos_frame, text="Max Açık Pozisyon:", width=15, anchor='w').pack(side=LEFT)
        self.max_positions = tb.IntVar(value=self.config.get('trading', {}).get('max_open_positions', 10))
        pos_spin = tb.Spinbox(pos_frame, from_=1, to=50, textvariable=self.max_positions, width=10)
        pos_spin.pack(side=LEFT, padx=5)
        
        # Risk per Trade
        risk_frame = tb.Frame(trading_frame)
        risk_frame.pack(fill=X, padx=10, pady=5)
        tb.Label(risk_frame, text="Risk per Trade (%):", width=15, anchor='w').pack(side=LEFT)
        self.risk_per_trade = tb.DoubleVar(value=self.config.get('trading', {}).get('risk_per_trade', 1.0))
        risk_spin = tb.Spinbox(risk_frame, from_=0.1, to=10.0, increment=0.1, 
                              textvariable=self.risk_per_trade, width=10)
        risk_spin.pack(side=LEFT, padx=5)
        
        # Kaydet butonu
        save_trading_btn = tb.Button(trading_frame, text="💾 Trading Ayarlarını Kaydet", 
                                    command=self.save_trading_settings, bootstyle="success")
        save_trading_btn.pack(pady=10)
        
        # Sistem bilgileri
        info_frame = tb.Labelframe(self.settings_tab, text="ℹ️ Sistem Bilgileri", bootstyle="secondary")
        info_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        info_text = scrolledtext.ScrolledText(info_frame, height=10, font=('Consolas', 9), 
                                             bg='#1a1a1a', fg='#cccccc')
        info_text.pack(fill=BOTH, expand=True, padx=5, pady=5)
        info_text.insert('1.0', f"""
🚀 AI Trading Platform v10.0 - Professional Edition

📊 Özellikler:
• Ensemble AI Model (XGBoost + LightGBM + RandomForest)
• 32 Feature Engineering
• Adaptif Öğrenme Sistemi (24/7)
• Market Regime Filtering
• BTC Correlation Control
• Multi-Timeframe Analysis
• Dynamic Risk Management

💾 Veritabanı: {self.db.db_name}
📈 Model Dosyaları: ml_model_v24_*.pkl

⚙️ Sistem Durumu: Aktif
🔄 Güncelleme: Gerçek Zamanlı
        """)
        info_text.config(state='disabled')

    def save_telegram_settings(self):
        """Telegram ayarlarını kaydet"""
        if 'telegram' not in self.config:
            self.config['telegram'] = {}
        
        self.config['telegram']['bot_token'] = self.telegram_token.get()
        self.config['telegram']['chat_id'] = self.telegram_chat_id.get()
        self.config['telegram']['enabled'] = self.telegram_enabled.get()
        self.config['telegram']['send_signals'] = self.send_signals.get()
        self.config['telegram']['send_results'] = self.send_results.get()
        self.config['telegram']['send_reports'] = self.send_reports.get()
        
        self.save_config()
        messagebox.showinfo("Başarılı", "Telegram ayarları kaydedildi!")

    def save_trading_settings(self):
        """Trading ayarlarını kaydet"""
        if 'trading' not in self.config:
            self.config['trading'] = {}
        
        self.config['trading']['min_confidence'] = self.min_confidence.get()
        self.config['trading']['max_open_positions'] = self.max_positions.get()
        self.config['trading']['risk_per_trade'] = self.risk_per_trade.get()
        
        self.save_config()
        # Backend'e de haber ver
        self.queues['telegram_queue'].put({'action': 'RELOAD_CONFIG'})
        messagebox.showinfo("Başarılı", "Trading ayarları kaydedildi ve uygulandı!")

    def setup_filter_settings(self):
        """Filtre ayarları sekmesi"""
        self.filter_widgets = {}
        self.feature_vars = {}
        
        # FİLTRE AÇIKLAMALARI
        FILTER_DESCRIPTIONS = {
            "MIN_CONFIDENCE_HIGH": "Yüksek öncelikli sinyaller için gereken minimum yapay zeka güven skoru (0.0 - 1.0).",
            "MIN_CONFIDENCE_MEDIUM": "Orta öncelikli sinyaller için gereken minimum yapay zeka güven skoru.",
            "MIN_CONFIDENCE_LOW": "Düşük öncelikli sinyaller için gereken minimum yapay zeka güven skoru.",
            "MAX_STOCH_K": "Stochastic K değeri bu seviyenin üzerindeyse ALIM yapılmaz (Aşırı alım bölgesi).",
            "MAX_STOCH_D": "Stochastic D değeri bu seviyenin üzerindeyse ALIM yapılmaz.",
            "MIN_STOCH_RSI_K": "StochRSI K değeri bu seviyenin altındaysa ALIM yapılmaz (Momentum çok düşük).",
            "MAX_STOCH_RSI_K": "StochRSI K değeri bu seviyenin üzerindeyse ALIM yapılmaz (Aşırı şişmiş).",
            "MIN_PRICE_CHANGE_5M": "Son 5 dakikadaki minimum fiyat değişimi (%). Çok sert düşüşlerde alımı engeller.",
            "MAX_PRICE_CHANGE_5M": "Son 5 dakikadaki maksimum fiyat değişimi (%). Çok sert yükselişlerde FOMO'yu engeller.",
            "MIN_DIST_TO_RES": "En yakın dirence olan minimum mesafe (%). Kar marjı bırakmak için gereklidir.",
            "MAX_DIST_TO_RES": "En yakın dirence olan maksimum mesafe (%).",
            "MIN_DIST_TO_SUP": "En yakın desteğe olan minimum mesafe (%).",
            "MAX_ATR_PERCENT": "Maksimum volatilite (ATR/Fiyat %). Çok oynak piyasalarda işlem açmayı engeller.",
            "MAX_BB_WIDTH": "Bollinger Bandı genişliği. Bantlar çok açıksa (yüksek volatilite) işlem açmaz.",
            "RSI_OVERBOUGHT": "RSI bu değerin üzerindeyse aşırı alım var demektir, işlem açılmaz.",
            "RSI_OVERSOLD": "RSI bu değerin altındaysa aşırı satım var demektir.",
            "MAX_WILLR_14": "Williams %R bu değerin üzerindeyse (örn: -10) aşırı alım var demektir.",
            "MAX_CCI_14": "CCI bu değerin üzerindeyse aşırı alım var demektir.",
            "MIN_BTC_CORR": "Bitcoin ile minimum korelasyon. BTC ile ters hareket eden coinleri filtreler.",
            "MAX_BTC_CORR": "Bitcoin ile maksimum korelasyon.",
            "MIN_TREND_STRENGTH": "Minimum trend gücü (ADX benzeri). Yatay piyasada işlem açmayı azaltır.",
            "MAX_TREND_STRENGTH": "Maksimum trend gücü. Trend çok şişmişse girmeyi engeller.",
            "MAX_EMA12_DIST": "Fiyatın EMA12'den maksimum uzaklığı (%). Çok açılmışsa düzeltme riski vardır.",
            "MAX_EMA50_DIST": "Fiyatın EMA50'den maksimum uzaklığı (%).",
            "TRAILING_STOP_ENABLED": "İz süren stop (Trailing Stop) özelliğini açar/kapatır.",
            "TRAILING_STOP_ACTIVATION": "Trailing Stop'un devreye girmesi için gereken minimum kar oranı (%).",
            "TRAILING_STOP_DISTANCE": "Fiyat zirveden bu kadar (%) düştüğünde stop olur.",
            "PARTIAL_TP_ENABLED": "Kademeli kar al (Partial Take Profit) özelliğini açar/kapatır."
        }

        canvas = tk.Canvas(self.filters_tab, bg=self.style.colors.bg)
        scrollbar = tb.Scrollbar(self.filters_tab, orient="vertical", command=canvas.yview)
        scrollable_frame = tb.Frame(canvas)
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # --- Ana Kontroller ---
        controls_frame = tb.Labelframe(scrollable_frame, text="🤖 Ana Kontroller", bootstyle="primary", padding=10)
        controls_frame.pack(fill=X, padx=10, pady=10, anchor="w")
        
        sl_key = "SMART_LEARNING_ENABLED"
        sl_var = tb.BooleanVar(value=self.config.get('enabled_features', {}).get(sl_key, True))
        sl_cb = tb.Checkbutton(controls_frame, text="Akıllı Öğrenme ve Otomatik Optimizasyonu Etkinleştir",
                               variable=sl_var, bootstyle="success-round-toggle")
        sl_cb.pack(anchor='w', padx=5, pady=5)
        self.feature_vars[sl_key] = sl_var

        # --- Filtre Grupları ---
        groups = {
            "Stochastic Filtreleri": ("FILTER_STOCH_ENABLED", ["MAX_STOCH_K", "MAX_STOCH_D", "MIN_STOCH_RSI_K", "MAX_STOCH_RSI_K"]),
            "Fiyat & Mesafe Filtreleri": ("FILTER_PRICE_DIST_ENABLED", ["MIN_PRICE_CHANGE_5M", "MAX_PRICE_CHANGE_5M", "MIN_DIST_TO_RES", "MAX_DIST_TO_RES", "MIN_DIST_TO_SUP"]),
            "Volatilite & Osilatör Filtreleri": ("FILTER_VOLATILITY_RSI_ENABLED", ["MAX_ATR_PERCENT", "MAX_BB_WIDTH", "RSI_OVERBOUGHT", "RSI_OVERSOLD", "MAX_WILLR_14", "MAX_CCI_14"]),
            "Korelasyon & Trend Filtreleri": ("FILTER_CORR_TREND_ENABLED", ["MIN_BTC_CORR", "MAX_BTC_CORR", "MIN_TREND_STRENGTH", "MAX_TREND_STRENGTH", "MAX_EMA12_DIST", "MAX_EMA50_DIST"]),
            "Risk Yönetimi": ("FILTER_RISK_MGT_ENABLED", ["TRAILING_STOP_ENABLED", "TRAILING_STOP_ACTIVATION", "TRAILING_STOP_DISTANCE", "PARTIAL_TP_ENABLED"])
        }

        # Confidence ayarları ayrı (her zaman aktif)
        conf_frame = tb.Labelframe(scrollable_frame, text="Confidence Ayarları", bootstyle="info", padding=10)
        conf_frame.pack(fill=X, padx=10, pady=5, anchor="w")
        for key in ["MIN_CONFIDENCE_HIGH", "MIN_CONFIDENCE_MEDIUM", "MIN_CONFIDENCE_LOW"]:
            desc = FILTER_DESCRIPTIONS.get(key)
            self.create_filter_widget(conf_frame, key, description=desc)

        for group_name, (enable_key, filters) in groups.items():
            group_frame = tb.Labelframe(scrollable_frame, text=group_name, bootstyle="info", padding=10)
            group_frame.pack(fill=X, padx=10, pady=5, anchor="w")
            
            # Grup anahtarı
            group_var = tb.BooleanVar(value=self.config.get('enabled_features', {}).get(enable_key, True))
            group_cb = tb.Checkbutton(group_frame, text="Bu Filtre Grubunu Etkinleştir", variable=group_var, bootstyle="info-round-toggle")
            group_cb.pack(anchor='w', pady=(0, 10))
            self.feature_vars[enable_key] = group_var

            # Widget'ları oluştur
            child_widgets = []
            for key in filters:
                # Açıklamayı sözlükten al
                desc = FILTER_DESCRIPTIONS.get(key)
                widget_frame = self.create_filter_widget(group_frame, key, description=desc)
                child_widgets.append(widget_frame)
            
            # Toggle fonksiyonu
            def toggle_state(is_enabled, widgets):
                for frame in widgets:
                    for child in frame.winfo_children():
                        try:
                            child.configure(state="normal" if is_enabled else "disabled")
                        except tk.TclError:
                            pass
            
            group_var.trace_add("write", lambda *args, v=group_var, w=child_widgets: toggle_state(v.get(), w))
            toggle_state(group_var.get(), child_widgets) # İlk durumu ayarla

        save_btn = tb.Button(scrollable_frame, text="💾 Tüm Ayarları Kaydet", command=self.save_filter_settings, bootstyle="success-outline", width=30)
        save_btn.pack(pady=20)

    def create_filter_widget(self, parent, key, description=None):
        """Tek bir filtre widget'ı oluşturur ve çerçevesini döndürür"""
        frame = tb.Frame(parent)
        frame.pack(fill=X, pady=5) # Padding artırıldı
        
        # Üst kısım: Etiket ve Değer
        top_frame = tb.Frame(frame)
        top_frame.pack(fill=X)
        
        tb.Label(top_frame, text=f"{key}:", width=25, anchor='w', font=('Segoe UI', 9, 'bold')).pack(side=LEFT)
        
        current_value = self.config.get('filters', {}).get(key)
        
        if isinstance(current_value, bool):
            var = tb.BooleanVar(value=current_value)
            widget = tb.Checkbutton(top_frame, variable=var, bootstyle="success-round-toggle")
            widget.pack(side=LEFT)
            self.filter_widgets[key] = (var, 'bool')
        elif isinstance(current_value, int):
            var = tb.IntVar(value=current_value)
            widget = tb.Spinbox(top_frame, from_=0, to=100, textvariable=var, width=12)
            widget.pack(side=LEFT, padx=5)
            self.filter_widgets[key] = (var, 'int')
        elif isinstance(current_value, float):
            var = tb.DoubleVar(value=round(current_value, 4))
            increment = 0.01 if 'CONFIDENCE' in key or 'CHANGE' in key else 0.1
            if 'BTC_CORR' in key: increment = 0.05
            from_ = -10.0 if 'MIN' in key else 0.0
            to_ = 100.0
            widget = tb.Spinbox(top_frame, from_=from_, to=to_, increment=increment, textvariable=var, width=12, format="%.4f")
            widget.pack(side=LEFT, padx=5)
            self.filter_widgets[key] = (var, 'float')
            
        # Alt kısım: Açıklama (Varsa)
        if description:
            tb.Label(frame, text=description, font=('Segoe UI', 8, 'italic'), bootstyle="secondary").pack(fill=X, padx=(25, 0))
        
        return frame

    def setup_strategy_settings(self):
        """Strateji ve TP/SL Ayarları Sekmesi - GELİŞMİŞ VERSİYON"""
        canvas = tk.Canvas(self.strategy_tab, bg=self.style.colors.bg)
        scrollbar = tb.Scrollbar(self.strategy_tab, orient="vertical", command=canvas.yview)
        scrollable_frame = tb.Frame(canvas)
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.strategy_widgets = {}

        # --- 1. SABİT TP / SL ORANLARI ---
        tpsl_frame = tb.Labelframe(scrollable_frame, text="1️⃣ Sabit Kar Al (TP) ve Zarar Durdur (SL) Oranları", bootstyle="primary", padding=15)
        tpsl_frame.pack(fill=X, padx=10, pady=10)
        
        tb.Label(tpsl_frame, text="Botun sinyal üretirken kullanacağı TEMEL oranlardır. Her işlem bu değerlerle başlar.", 
                 bootstyle="secondary", font=('Segoe UI', 9, 'italic')).pack(fill=X, pady=(0, 10))
        
        grid_frame = tb.Frame(tpsl_frame)
        grid_frame.pack(fill=X)
        
        tb.Label(grid_frame, text="Öncelik (Priority)", font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, padx=10, pady=5, sticky='w')
        tb.Label(grid_frame, text="Take Profit (%)", font=('Segoe UI', 10, 'bold'), foreground='#00ff00').grid(row=0, column=1, padx=10, pady=5)
        tb.Label(grid_frame, text="Stop Loss (%)", font=('Segoe UI', 10, 'bold'), foreground='#ff5555').grid(row=0, column=2, padx=10, pady=5)
        
        priorities = [("YÜKSEK (High)", "HIGH"), ("ORTA (Medium)", "MEDIUM"), ("DÜŞÜK (Low)", "LOW")]
        for i, (label, key_suffix) in enumerate(priorities):
            row = i + 1
            tb.Label(grid_frame, text=label).grid(row=row, column=0, padx=10, pady=5, sticky='w')
            
            tp_key = f"TP_PCT_{key_suffix}"
            tp_val = self.config.get('filters', {}).get(tp_key, 1.5)
            tp_var = tb.DoubleVar(value=tp_val)
            tb.Spinbox(grid_frame, from_=0.1, to=50.0, increment=0.1, textvariable=tp_var, width=10).grid(row=row, column=1, padx=10, pady=5)
            self.strategy_widgets[tp_key] = tp_var
            
            sl_key = f"SL_PCT_{key_suffix}"
            sl_val = self.config.get('filters', {}).get(sl_key, 1.0)
            sl_var = tb.DoubleVar(value=sl_val)
            tb.Spinbox(grid_frame, from_=0.1, to=50.0, increment=0.1, textvariable=sl_var, width=10).grid(row=row, column=2, padx=10, pady=5)
            self.strategy_widgets[sl_key] = sl_var

        # --- 2. DİNAMİK TP/SL AYARLARI (YENİ) ---
        dyn_frame = tb.Labelframe(scrollable_frame, text="2️⃣ Dinamik TP/SL Ayarı (Pozisyon Büyüklüğüne Göre)", bootstyle="warning", padding=15)
        dyn_frame.pack(fill=X, padx=10, pady=10)

        dyn_enabled_key = "DYNAMIC_TPSL_ENABLED"
        dyn_enabled_val = self.config.get('filters', {}).get(dyn_enabled_key, False)
        dyn_enabled_var = tb.BooleanVar(value=dyn_enabled_val)
        
        tb.Checkbutton(dyn_frame, text="Dinamik TP/SL Genişletmeyi Etkinleştir", variable=dyn_enabled_var, bootstyle="warning-round-toggle").pack(anchor='w')
        self.strategy_widgets[dyn_enabled_key] = dyn_enabled_var
        
        tb.Label(dyn_frame, text="Eğer açılırsa: Bot kendine çok güvendiğinde (büyük pozisyon açtığında), yukarıdaki sabit TP oranını belirli bir miktar artırır.", 
                 bootstyle="secondary", wraplength=600).pack(fill=X, pady=5)

        factor_frame = tb.Frame(dyn_frame)
        factor_frame.pack(fill=X, pady=5)
        tb.Label(factor_frame, text="Genişletme Çarpanı (0.1 = %10):").pack(side=LEFT)
        
        dyn_factor_key = "DYNAMIC_TPSL_FACTOR"
        dyn_factor_val = self.config.get('filters', {}).get(dyn_factor_key, 0.2)
        dyn_factor_var = tb.DoubleVar(value=dyn_factor_val)
        tb.Spinbox(factor_frame, from_=0.0, to=1.0, increment=0.05, textvariable=dyn_factor_var, width=10).pack(side=LEFT, padx=10)
        self.strategy_widgets[dyn_factor_key] = dyn_factor_var

        # --- 3. TRAILING STOP (İZ SÜREN STOP) ---
        ts_frame = tb.Labelframe(scrollable_frame, text="3️⃣ İz Süren Stop (Trailing Stop)", bootstyle="info", padding=15)
        ts_frame.pack(fill=X, padx=10, pady=10)

        ts_enabled_key = "TRAILING_STOP_ENABLED"
        ts_enabled_val = self.config.get('filters', {}).get(ts_enabled_key, True)
        ts_enabled_var = tb.BooleanVar(value=ts_enabled_val)
        tb.Checkbutton(ts_frame, text="Trailing Stop Etkinleştir", variable=ts_enabled_var, bootstyle="info-round-toggle").pack(anchor='w')
        self.strategy_widgets[ts_enabled_key] = ts_enabled_var
        
        tb.Label(ts_frame, text="Fiyat yükseldikçe Stop Loss seviyesini de yukarı çeker, karı korur.", bootstyle="secondary").pack(fill=X, pady=5)

        ts_grid = tb.Frame(ts_frame)
        ts_grid.pack(fill=X)
        
        # Activation
        tb.Label(ts_grid, text="Devreye Girme Karı (%):").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        ts_act_key = "TRAILING_STOP_ACTIVATION"
        ts_act_val = self.config.get('filters', {}).get(ts_act_key, 0.5)
        ts_act_var = tb.DoubleVar(value=ts_act_val)
        tb.Spinbox(ts_grid, from_=0.1, to=10.0, increment=0.1, textvariable=ts_act_var, width=8).grid(row=0, column=1, padx=5, pady=5)
        self.strategy_widgets[ts_act_key] = ts_act_var
        
        # Distance
        tb.Label(ts_grid, text="Takip Mesafesi (%):").grid(row=0, column=2, padx=5, pady=5, sticky='w')
        ts_dist_key = "TRAILING_STOP_DISTANCE"
        ts_dist_val = self.config.get('filters', {}).get(ts_dist_key, 0.8)
        ts_dist_var = tb.DoubleVar(value=ts_dist_val)
        tb.Spinbox(ts_grid, from_=0.1, to=20.0, increment=0.1, textvariable=ts_dist_var, width=10).grid(row=0, column=3, padx=5, pady=5)
        self.strategy_widgets[ts_dist_key] = ts_dist_var

        # --- 4. KADEMELİ KAR AL (PARTIAL TP) ---
        ptp_frame = tb.Labelframe(scrollable_frame, text="4️⃣ Kademeli Kar Al (Partial Take Profit)", bootstyle="success", padding=15)
        ptp_frame.pack(fill=X, padx=10, pady=10)
        
        ptp_enabled_key = "PARTIAL_TP_ENABLED"
        ptp_enabled_val = self.config.get('filters', {}).get(ptp_enabled_key, True)
        ptp_enabled_var = tb.BooleanVar(value=ptp_enabled_val)
        tb.Checkbutton(ptp_frame, text="Kademeli Kar Almayı Etkinleştir", variable=ptp_enabled_var, bootstyle="success-round-toggle").pack(anchor='w')
        self.strategy_widgets[ptp_enabled_key] = ptp_enabled_var

        ptp_grid = tb.Frame(ptp_frame)
        ptp_grid.pack(fill=X, pady=10)
        
        tb.Label(ptp_grid, text="Kademe", font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, padx=10, pady=5)
        tb.Label(ptp_grid, text="Hedef Kar (%)", font=('Segoe UI', 9, 'bold')).grid(row=0, column=1, padx=10, pady=5)
        tb.Label(ptp_grid, text="Kapatılacak Miktar (%)", font=('Segoe UI', 9, 'bold')).grid(row=0, column=2, padx=10, pady=5)
        
        for i in range(1, 4):
            row = i
            tb.Label(ptp_grid, text=f"{i}. Kademe").grid(row=row, column=0, padx=10, pady=5)
            
            t_key = f"PARTIAL_TP_{i}_TARGET"
            t_val = self.config.get('filters', {}).get(t_key, 1.0 * i)
            t_var = tb.DoubleVar(value=t_val)
            tb.Spinbox(ptp_grid, from_=0.1, to=50.0, increment=0.1, textvariable=t_var, width=10).grid(row=row, column=1, padx=10, pady=5)
            self.strategy_widgets[t_key] = t_var
            
            a_key = f"PARTIAL_TP_{i}_AMOUNT"
            a_val = self.config.get('filters', {}).get(a_key, 30)
            a_var = tb.IntVar(value=a_val)
            tb.Spinbox(ptp_grid, from_=0, to=100, increment=5, textvariable=a_var, width=10).grid(row=row, column=2, padx=10, pady=5)
            self.strategy_widgets[a_key] = a_var

        # Kaydet Butonu
        save_btn = tb.Button(scrollable_frame, text="💾 TÜM STRATEJİ AYARLARINI KAYDET", command=self.save_strategy_settings, bootstyle="success", width=40)
        save_btn.pack(pady=30)

    def save_strategy_settings(self):
        """Strateji ayarlarını kaydet"""
        if 'filters' not in self.config: self.config['filters'] = {}
        
        for key, var in self.strategy_widgets.items():
            try:
                val = var.get()
                if isinstance(val, float):
                    self.config['filters'][key] = round(val, 4)
                elif isinstance(val, bool):
                    self.config['filters'][key] = bool(val)
                else:
                    self.config['filters'][key] = int(val)
            except Exception as e:
                logging.error(f"Strateji ayarı okuma hatası {key}: {e}")
        
        self.save_config()
        self.queues['telegram_queue'].put({'action': 'RELOAD_CONFIG'})
        messagebox.showinfo("Başarılı", "✅ Strateji ve TP/SL ayarları başarıyla kaydedildi!\nYeni ayarlar anında devreye alındı.")

    def save_filter_settings(self):
        """Filtre ayarlarını config dosyasına kaydet"""
        if 'filters' not in self.config: self.config['filters'] = {}
        if 'enabled_features' not in self.config: self.config['enabled_features'] = {}

        # Etkin özellikleri kaydet
        for key, var in self.feature_vars.items():
            self.config['enabled_features'][key] = var.get()

        # Bireysel filtre değerlerini kaydet
        for key, (var, type_str) in self.filter_widgets.items():
            try:
                value = var.get()
                if type_str == 'float': self.config['filters'][key] = round(float(value), 4)
                elif type_str == 'int': self.config['filters'][key] = int(value)
                else: self.config['filters'][key] = bool(value)
            except Exception as e:
                logging.error(f"Filtre değeri okuma hatası '{key}': {e}")
                
        self.save_config()
        self.queues['telegram_queue'].put({'action': 'RELOAD_CONFIG'})
        messagebox.showinfo("Başarılı", "Tüm ayarlar kaydedildi ve anında uygulandı!")


    def setup_logging(self):
        """Loglama ayarı"""
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        class QueueHandler(logging.Handler):
            def __init__(self, queue):
                super().__init__()
                self.queue = queue
            
            def emit(self, record):
                self.queue.put(self.format(record))
        
        queue_handler = QueueHandler(self.queues["log"])
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', '%H:%M:%S')
        queue_handler.setFormatter(formatter)
        root_logger.addHandler(queue_handler)

    def update_live_pnl(self, signal_id, pnl_value):
            """Anlık PnL güncelleme"""
            try:
                for item in self.signal_tree.get_children():
                    values = self.signal_tree.item(item)['values']
                    if values and int(values[0]) == int(signal_id):
                        # Sadece işlem açıksa güncelle
                        current_status = values[11] # Durum 11. sütunda
                        if current_status == 'OPEN':
                            new_values = list(values)
                            new_values[10] = f"{pnl_value:+.2f}%" # PnL 10. sütunda
                            
                            tags = ['POSITIVE' if pnl_value > 0 else 'NEGATIVE']
                            self.signal_tree.item(item, values=new_values, tags=tags)
                        break
            except Exception:
                pass
    
    def update_live_status(self, signal_id, new_status, pnl_pct, close_price):
            """İşlem kapandığında satırı anında güncelle"""
            try:
                for item in self.signal_tree.get_children():
                    values = self.signal_tree.item(item)['values']
                    if values and int(values[0]) == int(signal_id):
                        new_values = list(values)
                        
                        # Sütun İndeksleri (Yeni yapıya göre): 
                        # 5: Kapanış Fiyatı
                        # 10: PnL% 
                        # 11: Durum
                        
                        new_values[5] = f"{close_price:.4f}"     
                        new_values[10] = f"{pnl_pct:+.2f}%"      
                        new_values[11] = new_status              
                        
                        tags = []
                        if 'SUCCESS' in new_status:
                            tags.append('SUCCESS')
                        elif 'FAILED' in new_status:
                            tags.append('FAILED')
                        else:
                            tags.append('OPEN')
                            
                        self.signal_tree.item(item, values=new_values, tags=tags)
                        break
            except Exception as e:
                logging.error(f"Canlı status güncelleme hatası: {e}")
    
    def poll_queues(self):
        """Kuyrukları işle - CANLI PNL VE İSTATİSTİK DÜZELTME"""
        try:
            # Heartbeat log (her 5 saniyede bir)
            if not hasattr(self, '_last_poll_log'): self._last_poll_log = 0
            if time.time() - self._last_poll_log > 5:
                # logging.debug("💓 Poll Queues Alive") 
                self._last_poll_log = time.time()

            # 0. YENİ: Focus (Rejim) Mesajlarını İşle (Canlı Güncelleme)
            for _ in range(10):
                if self.queues["focus"].empty(): break
                try:
                    msg = self.queues["focus"].get_nowait()
                    if isinstance(msg, dict) and 'status' in msg:
                        status_text = msg['status']
                        # "PİYASA: SIDEWAYS - NEUTRAL" formatını parse et
                        if status_text.startswith("PİYASA:"):
                            # "PİYASA: " kısmını at
                            content = status_text.replace("PİYASA:", "").strip()
                            # " - " ile ayır (Rejim - Sentiment)
                            parts = content.split("-")
                            if parts:
                                 regime = parts[0].strip()
                                 self.current_market_regime = regime
                                 # Anlık güncelleme (kart varsa)
                                 if hasattr(self, 'summary_cards') and 'regime' in self.summary_cards:
                                     self.summary_cards['regime'].config(text=regime)
                except Exception as e:
                    logging.error(f"Focus queue hatası: {e}")

            # 1. Yeni Sinyalleri Ekle (DB'ye yaz ve listeye ekle)
            for _ in range(20): 
                if self.queues["db_signal_queue"].empty(): break
                signal = self.queues["db_signal_queue"].get_nowait()
                signal_id = self.db.insert_signal(signal)
                if signal_id:
                    signal['id'] = signal_id
                    self.queues["tracker_start_queue"].put(signal)
                    # Listeyi yenile ki yeni sinyal görünsün
                    self.refresh_signals()
                
                # 2. İşlem Kapanışları (Status Güncellemeleri)
            # 2. İşlem Kapanışları (Status Güncellemeleri)
            stats_needs_update = False
            for _ in range(20):
                if self.queues["db_update_queue"].empty(): break
                try:
                    update = self.queues["db_update_queue"].get_nowait()
                    
                    # Sadece kapanış güncellemelerini işle (Status değişimi)
                    if 'status' in update:
                        logging.info(f"📥 GUI Update Alındı: ID={update.get('id')} Status={update.get('status')}")
                        self.db.update_signal_status(
                            update['id'], 
                            update['status'], 
                            update['close_time'],
                            update.get('close_price', 0),
                            update.get('pnl_percentage', 0)
                        )
                        # Kapanan işlemi listeden güncelle (veya kaldır)
                        self.refresh_signals()
                        # İstatistikleri güncellemesi gerektiğini işaretle
                        stats_needs_update = True
                except Exception as e:
                    logging.error(f"DB Update Queue işleme hatası: {e}")

            # Eğer bir işlem kapandıysa Dashboard ve İstatistikleri HEMEN yenile
            if stats_needs_update:
                self.refresh_dashboard()
                self.refresh_statistics()
                
            # 3. SAATLİK KENDİ KENDİNİ EĞİTME DÖNGÜSÜ (HOURLY SELF-LEARNING)
            current_time = time.time()
            if not hasattr(self, 'last_optimization_time'):
                self.last_optimization_time = current_time
            
            # Her 3600 saniyede (1 saat) bir çalıştır
            if current_time - self.last_optimization_time > 3600:
                logging.info("🧠 Saatlik Öğrenme Döngüsü Başlatılıyor...")
                try:
                    # 1. Analiz yap ve önerileri al
                    recommendations = self.db.generate_optimal_config()
                    
                    # 2. Eğer öneri varsa uygula
                    if recommendations and 'filters' in recommendations:
                        self.apply_optimized_settings(recommendations)
                        logging.info("✅ Saatlik optimizasyon tamamlandı ve uygulandı.")
                            
                except Exception as e:
                    logging.error(f"Saatlik optimizasyon hatası: {e}")
                finally:
                    self.last_optimization_time = current_time # Hata olsa da süreyi sıfırla ki döngüye girmesin
                
            # 4. Tracker Güncellemeleri (CANLI PNL - DB YAZMADAN DİREK EKRANA)
            for _ in range(100): # Yüksek hız için limit 100
                if self.queues["tracker_gui_update"].empty(): break
                update = self.queues["tracker_gui_update"].get_nowait()
                
                # DİKKAT: DB'ye yazma işlemi yapmıyoruz (çok yavaşlatır).
                # Doğrudan ekrandaki satırı bulup güncelliyoruz.
                self.update_live_pnl(update['id'], update['pnl_pct'])

            # 5. Logları İşle
            for _ in range(20):
                if self.queues["log"].empty(): break
                log_message = self.queues["log"].get_nowait()
                self.log_text.config(state='normal')
                self.log_text.insert(tk.END, log_message + '\n')
                self.log_text.see(tk.END)
                self.log_text.config(state='disabled')
                    
        except Exception as e:
            logging.error(f"Queue error: {e}")
            
        # Döngü hızı: 50ms (Daha akıcı olması için düşürdük)
        self.root.after(50, self.poll_queues)

    def refresh_data(self):
        """Verileri yenile"""
        try:
            self.refresh_signals()
            self.refresh_dashboard()
            self.refresh_statistics()
        except Exception as e:
            logging.error(f"Refresh data hatası: {e}")

    def refresh_signals(self):
            """Sinyal listesini yenile"""
            try:
                if not hasattr(self, 'signal_tree'): return
                
                signals = self.db.get_signals_for_gui(limit=200)
                self.signal_tree.delete(*self.signal_tree.get_children())
                
                status_filter = self.status_filter.get() if hasattr(self, 'status_filter') else 'Tümü'
                priority_filter = self.priority_filter.get() if hasattr(self, 'priority_filter') else 'Tümü'
                
                for sig in signals:
                    if not sig: continue
                    try:
                        # 16 Sütun verisini al
                        (id, symbol, strategy, strength, sig_type, entry, tp, sl, status, timestamp, 
                         priority, current_pnl, quality_score, confidence, closed_pnl, close_price) = sig
                        
                        # Filtreleme (LIKE mantığı)
                        if status_filter != 'Tümü':
                            if status_filter == 'SUCCESS' and 'SUCCESS' not in status: continue
                            if status_filter == 'FAILED' and 'FAILED' not in status: continue
                            if status_filter == 'OPEN' and status != 'OPEN': continue
                            
                        if priority_filter != 'Tümü' and priority != priority_filter: continue
                        
                        time_str = timestamp.strftime('%Y-%m-%d %H:%M:%S') if isinstance(timestamp, datetime.datetime) else str(timestamp)
                        
                        # Veri güvenliği (None yerine 0.0)
                        entry = entry if entry else 0.0
                        tp = tp if tp else 0.0
                        sl = sl if sl else 0.0
                        
                        # MANTIK: İşlem kapalıysa Kapanış Verilerini kullan
                        is_closed = status != 'OPEN'
                        
                        display_pnl = closed_pnl if is_closed else (current_pnl if current_pnl else 0.0)
                        display_close_price = f"{close_price:.4f}" if (is_closed and close_price) else "-"
                        
                        values = (
                            id, symbol or 'N/A', sig_type or 'N/A', priority or 'MEDIUM', 
                            f"{entry:.4f}", 
                            display_close_price, # Kapanış Fiyatı
                            f"{tp:.4f}", f"{sl:.4f}",
                            f"{confidence*100:.1f}%" if confidence else "N/A",
                            f"{quality_score:.0f}" if quality_score else "N/A",
                            f"{display_pnl:+.2f}%",
                            status or 'OPEN', time_str
                        )
                        
                        tag = 'OPEN'
                        if status == 'OPEN':
                            tag = 'POSITIVE' if display_pnl > 0 else 'NEGATIVE' if display_pnl < 0 else 'OPEN'
                        elif 'SUCCESS' in status: # LIKE mantığı
                            tag = 'SUCCESS'
                        elif 'FAILED' in status:
                            tag = 'FAILED'
                            
                        self.signal_tree.insert('', 'end', values=values, tags=(tag,))
                    except Exception as e:
                        continue
            except Exception as e:
                logging.error(f"Sinyal yenileme hatası: {e}")
        
    def refresh_dashboard(self):
        """Dashboard'u yenile"""
        try:
            if not hasattr(self, 'summary_cards'):
                return
                
            stats = self.db.get_performance_stats()
            
            if 'TOTAL' in stats:
                total = stats['TOTAL']
                total_val = total.get('total', 0) or 0
                win_rate = total.get('win_rate', 0) or 0.0
                pnl_pct = total.get('pnl_percentage', 0) or 0.0
                avg_pnl = total.get('avg_pnl', 0) or 0.0
                
                self.summary_cards['total'].config(text=f"{total_val}")
                self.summary_cards['winrate'].config(text=f"{win_rate:.1f}%")
                self.summary_cards['pnl'].config(text=f"{pnl_pct:+.2f}%")
                self.summary_cards['avg_pnl'].config(text=f"{avg_pnl:+.2f}%")
                
                # Update Regime Card
                # YENİ: Canlı veriyi öncelikli kullan
                regime = "Bilinmiyor"
                if hasattr(self, 'current_market_regime') and self.current_market_regime != "Bilinmiyor":
                    regime = self.current_market_regime
                else:
                    # Fallback to DB
                    regime = self.db.get_latest_market_regime()
                
                if 'regime' in self.summary_cards:
                    self.summary_cards['regime'].config(text=regime)
            
            # Grafikleri güncelle
            self.update_charts()
        except Exception as e:
            logging.error(f"Refresh dashboard hatası: {e}")

    def update_charts(self):
        """Grafikleri güncelle"""
        # Günlük performans grafiği
        try:
            if not hasattr(self, 'winrate_ax'):
                return
                
            daily_df = self.db.get_daily_performance(days_back=7)
            if not daily_df.empty and 'date' in daily_df.columns and 'win_rate' in daily_df.columns:
                # Win Rate grafiği
                self.winrate_ax.clear()
                # Tarihleri datetime objesine çevir
                dates = pd.to_datetime(daily_df['date']).values
                win_rates = daily_df['win_rate'].fillna(0).astype(float).values
                self.winrate_ax.plot(dates, win_rates, 
                                    marker='o', color='#00ff00', linewidth=2, markersize=6)
                self.winrate_ax.fill_between(dates, win_rates, 
                                            alpha=0.3, color='#00ff00')
                self.winrate_ax.set_ylabel('Win Rate (%)', color='white')
                self.winrate_ax.set_ylim(0, 100)
                self.winrate_ax.grid(True, alpha=0.3)
                self.winrate_ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
                self.winrate_fig.autofmt_xdate()
                self.winrate_canvas.draw()
                
                # PnL grafiği
                if 'total_pnl' in daily_df.columns:
                    self.pnl_ax.clear()
                    pnl_values = daily_df['total_pnl'].fillna(0).astype(float).values
                    colors = ['#00ff00' if x > 0 else '#ff0000' for x in pnl_values]
                    self.pnl_ax.bar(dates, pnl_values, color=colors, alpha=0.7)
                    self.pnl_ax.axhline(y=0, color='white', linestyle='--', linewidth=1)
                    self.pnl_ax.set_ylabel('Toplam PnL (%)', color='white')
                    self.pnl_ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
                    self.pnl_fig.autofmt_xdate()
                    self.pnl_canvas.draw()
        except Exception as e:
            logging.error(f"Grafik güncelleme hatası: {e}")
        
        # Saatlik performans
        try:
            if not hasattr(self, 'hourly_ax'):
                return
                
            hourly_stats = self.db.get_hourly_performance_stats(hours_back=24)
            if hourly_stats:
                hours = list(range(24))
                win_rates = [hourly_stats[h].get('win_rate', 0) or 0.0 for h in hours]
                
                self.hourly_ax.clear()
                self.hourly_ax.bar(hours, win_rates, color='#00aaff', alpha=0.7)
                self.hourly_ax.set_xlabel('Saat', color='white')
                self.hourly_ax.set_ylabel('Win Rate (%)', color='white')
                self.hourly_ax.set_xticks(range(0, 24, 2))
                self.hourly_ax.set_ylim(0, 100)
                self.hourly_ax.grid(True, alpha=0.3, axis='y')
                self.hourly_canvas.draw()
        except Exception as e:
            logging.error(f"Saatlik performans grafiği hatası: {e}")

    def refresh_statistics(self):
        """İstatistikleri yenile"""
        try:
            if not hasattr(self, 'priority_tree'):
                return
                
            stats = self.db.get_performance_stats()
            
            # Öncelik bazlı istatistikler
            self.priority_tree.delete(*self.priority_tree.get_children())
            for priority in ['HIGH', 'MEDIUM', 'LOW']:
                if priority in stats:
                    data = stats[priority]
                    total = data.get('total_trades', 0) or 0
                    wins = data.get('wins', 0) or 0
                    pnl_pct = data.get('pnl_percentage', 0) or 0.0
                    win_rate = data.get('win_rate', 0) or 0.0
                    
                    losses = total - wins
                    avg_pnl = pnl_pct / total if total > 0 else 0.0
                    
                    self.priority_tree.insert('', 'end', values=(
                        priority, total, wins, losses,
                        f"{win_rate:.1f}%", f"{pnl_pct:+.2f}%", f"{avg_pnl:+.2f}%"
                    ))
            
            # Performans dağılımı grafiği
            if stats and hasattr(self, 'dist_ax'):
                self.dist_ax.clear()
                priorities = ['HIGH', 'MEDIUM', 'LOW']
                win_rates = [stats[p].get('win_rate', 0) or 0.0 for p in priorities if p in stats]
                colors = ['#00ff00', '#ffaa00', '#ff0000']
                if win_rates:
                    self.dist_ax.bar(priorities[:len(win_rates)], win_rates, color=colors[:len(win_rates)], alpha=0.7)
                    self.dist_ax.set_ylabel('Win Rate (%)', color='white')
                    self.dist_ax.set_ylim(0, 100)
                    self.dist_ax.grid(True, alpha=0.3, axis='y')
                    self.dist_canvas.draw()
            
            # Sembol bazlı performans
            if hasattr(self, 'symbol_tree'):
                self.symbol_tree.delete(*self.symbol_tree.get_children())
                symbol_perf = self.db.get_symbol_performance(limit=10)
                for row in symbol_perf:
                    if row and len(row) >= 4:
                        symbol = row[0] or 'N/A'
                        total = row[1] if row[1] is not None else 0
                        wins = row[2] if row[2] is not None else 0
                        total_pnl = row[3] if row[3] is not None else 0.0
                        win_rate = (wins / total * 100) if total > 0 else 0
                        self.symbol_tree.insert('', 'end', values=(
                            symbol, total, wins, f"{win_rate:.1f}%", f"{total_pnl:+.2f}%"
                        ))
        except Exception as e:
            logging.error(f"Refresh statistics hatası: {e}")

    def auto_refresh_stats(self):
        """Otomatik istatistik yenileme - MEMORY OPTIMIZED"""
        self.refresh_statistics()
        self.root.after(30000, self.auto_refresh_stats)  # 5s → 30s (CPU tasarrufu)

    def on_close(self):
        """Kapatma"""
        print("Uygulama kapatılıyor...")
        self.is_running = False
        self.db.close_db()
        self.root.destroy()

def start_auto_optimizer_thread(app_instance):
    """Arka planda her saat başı optimizasyon yapar"""
    def run_optimizer():
        logging.info("🧠 Auto-Optimizer Thread Başlatıldı (60dk periyot)")
        next_run = time.time() + 3600
        
        while True:
            try:
                # App kapatıldıysa döngüden çık
                if app_instance and not getattr(app_instance, 'is_running', True):
                    break

                # Geri sayım güncellemesi
                remaining = int(next_run - time.time())
                if remaining > 0:
                    mins, secs = divmod(remaining, 60)
                    if app_instance and hasattr(app_instance, 'lbl_next_run') and app_instance.is_running:
                        try:
                            app_instance.root.after(0, lambda: app_instance.lbl_next_run.config(text=f"Sonraki Analiz: {mins}dk {secs}sn"))
                        except Exception:
                            break
                    time.sleep(1)
                    continue
                
                # Süre doldu, çalıştır
                if app_instance and app_instance.is_running:
                    app_instance.log_smart("🧠 Otomatik analiz başlıyor...")
                
                logging.info("🧠 Auto-Optimizer: Analiz başlıyor...")
                results = analyze_and_optimize() 
                logging.info("🧠 Auto-Optimizer: Analiz tamamlandı.")
                
                if app_instance and app_instance.is_running:
                    app_instance.log_smart("✅ Otomatik analiz tamamlandı.")
                    
                    # Analiz sonuçlarını GUI'ye yazdır
                    if results and isinstance(results, list):
                        for msg in results:
                            app_instance.log_smart(f"  -> {msg}")
                            
                    try:
                        app_instance.root.after(0, lambda: app_instance.lbl_last_run.config(text=f"Son Çalışma: {datetime.datetime.now().strftime('%H:%M:%S')}"))
                    except Exception:
                        break
                
                # Bir sonraki çalışma zamanını ayarla
                next_run = time.time() + 3600
                
            except Exception as e:
                logging.error(f"Auto-Optimizer Hatası: {e}")
                if app_instance and app_instance.is_running:
                    try:
                        app_instance.log_smart(f"❌ Hata: {str(e)}")
                    except Exception:
                        break
                time.sleep(60)

    thread = threading.Thread(target=run_optimizer, daemon=True)
    thread.start()

if __name__ == "__main__":
    try:
        import pandas as pd
        import numpy as np
        import time
        import threading
        import logging
    except ImportError as e:
        print(f"Gerekli kütüphane: {e}")
        input("Çıkmak için Enter...")
        exit(1)
    
    root = tb.Window(themename="darkly")
    app = ModernTradingApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    
    # Auto-Optimizer'ı başlat (App instance ile)
    start_auto_optimizer_thread(app)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.on_close()
