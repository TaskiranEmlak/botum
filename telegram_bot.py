#
# === telegram_bot.py (v1.0 - Gelişmiş Telegram Entegrasyonu) ===
#

import asyncio
import logging
import aiohttp
from typing import Dict, Any, Optional
import datetime
import queue

logger = logging.getLogger("telegram_bot")

class TelegramBot:
    """
    Telegram Bot sınıfı - Sinyal bildirimleri ve performans raporları gönderir
    """
    
    def __init__(self):
        self.bot_token = None
        self.chat_id = None
        self.is_initialized = False
        self.http_session: Optional[aiohttp.ClientSession] = None
        self._running = True
        
        # Performans raporlama ayarları
        self.last_performance_report = 0
        self.performance_report_interval = 1800  # 30 dakika

    async def initialize(self) -> bool:
        """Telegram botunu başlat"""
        try:
            # Bot token ve chat ID'yi config.json dosyasından al
            import json
            import os
            
            config_file = "config.json"
            if os.path.exists(config_file):
                try:
                    with open(config_file, 'r', encoding='utf-8') as f:
                        config = json.load(f)
                        telegram_config = config.get('telegram', {})
                        self.bot_token = telegram_config.get('bot_token', '')
                        self.chat_id = telegram_config.get('chat_id', '')
                        self.enabled = telegram_config.get('enabled', False)
                        self.send_signals = telegram_config.get('send_signals', True)
                        self.send_results = telegram_config.get('send_results', True)
                        self.send_reports = telegram_config.get('send_reports', True)
                except Exception as e:
                    logger.error(f"Config dosyası okuma hatası: {e}")
                    self.enabled = False
            else:
                self.bot_token = ""
                self.chat_id = ""
                self.enabled = False
            
            # Eğer token ve chat ID ayarlanmamışsa veya enabled=False ise, bot pasif çalışacak
            if not self.enabled or not self.bot_token or not self.chat_id:
                logger.warning("⚠️ Telegram Bot ayarlanmamış veya devre dışı. Bot pasif modda çalışacak.")
                return False
            
            self.http_session = aiohttp.ClientSession()
            self.is_initialized = True
            logger.info("✅ Telegram Bot başlatıldı")
            return True
            
        except Exception as e:
            logger.error(f"Telegram Bot başlatma hatası: {e}")
            return False

    async def _send_message(self, text: str) -> bool:
        """Telegram'a mesaj gönder"""
        if not self.is_initialized or not self.bot_token or not self.chat_id:
            return False
            
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        
        try:
            async with self.http_session.post(
                url,
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True
                },
                timeout=10
            ) as response:
                if response.status == 200:
                    return True
                else:
                    error_text = await response.text()
                    logger.error(f"Telegram mesaj gönderme hatası: {error_text}")
                    return False
                    
        except Exception as e:
            logger.error(f"Telegram bağlantı hatası: {e}")
            return False

    async def send_signal_message(self, signal_data: Dict[str, Any]):
        """Yeni sinyal mesajı gönder"""
        if not self.is_initialized or not self.enabled or not self.send_signals:
            return
            
        try:
            symbol = signal_data.get('symbol', 'N/A')
            signal_type = signal_data.get('signal_type', 'N/A')
            entry_price = signal_data.get('entry_price', 0)
            tp_price = signal_data.get('tp_price', 0)
            sl_price = signal_data.get('sl_price', 0)
            confidence = signal_data.get('confidence', 0)
            priority = signal_data.get('priority', 'MEDIUM')
            strength = signal_data.get('strength', 1)
            
            # Priority emojileri
            priority_emojis = {
                'HIGH': '🚀',
                'MEDIUM': '⚡', 
                'LOW': '🔔'
            }
            
            # Sinyal tipi emojileri
            type_emojis = {
                'BUY': '🟢',
                'SELL': '🔴'
            }
            
            priority_emoji = priority_emojis.get(priority, '🔔')
            type_emoji = type_emojis.get(signal_type, '⚪')
            
            # Güç yıldızları
            strength_stars = "⭐" * strength
            
            message = f"""
{priority_emoji} <b>YENİ SİNYAL | {priority}</b> {priority_emoji}

{type_emoji} <b>{symbol}</b> | {signal_type}
🎯 <b>Entry:</b> {entry_price:.4f}
✅ <b>TP:</b> {tp_price:.4f}
❌ <b>SL:</b> {sl_price:.4f}

💪 <b>Güç:</b> {strength_stars}
📊 <b>Güven:</b> {confidence*100:.1f}%
🎯 <b>Strateji:</b> ADVANCED_v4_{priority}

⚠️ <i>Bu bir yatırım tavsiyesi değildir. Kendi araştırmanızı yapın.</i>
"""
            
            success = await self._send_message(message)
            if success:
                logger.info(f"✅ Telegram sinyal mesajı gönderildi: {symbol}")
            else:
                logger.warning(f"❌ Telegram sinyal mesajı gönderilemedi: {symbol}")
                
        except Exception as e:
            logger.error(f"Telegram sinyal mesajı hazırlama hatası: {e}")

    async def send_trade_result(self, trade_data: Dict[str, Any]):
        """Trade sonucu mesajı gönder"""
        if not self.is_initialized or not self.enabled or not self.send_results:
            return
            
        try:
            trade_id = trade_data.get('id', 'N/A')
            status = trade_data.get('status', 'N/A')
            
            # Status emojileri
            status_emojis = {
                'SUCCESS (TP)': '🎉',
                'FAILED (SL)': '💥'
            }
            
            status_emoji = status_emojis.get(status, '🔔')
            
            message = f"""
{status_emoji} <b>İŞLEM SONUCU</b> {status_emoji}

📋 <b>ID:</b> #{trade_id}
🎯 <b>Durum:</b> {status}

⏰ <b>Zaman:</b> {datetime.datetime.now().strftime('%H:%M:%S')}
"""
            
            success = await self._send_message(message)
            if success:
                logger.info(f"✅ Telegram trade sonucu gönderildi: {trade_id}")
            else:
                logger.warning(f"❌ Telegram trade sonucu gönderilemedi: {trade_id}")
                
        except Exception as e:
            logger.error(f"Telegram trade sonucu mesajı hazırlama hatası: {e}")

    async def send_performance_report(self, performance_data: Dict[str, Any]):
        """Performans raporu gönder"""
        if not self.is_initialized or not self.enabled or not self.send_reports:
            return
            
        try:
            high_stats = performance_data.get('HIGH', {})
            medium_stats = performance_data.get('MEDIUM', {})
            low_stats = performance_data.get('LOW', {})
            total_stats = performance_data.get('TOTAL', {})
            
            # Performans durumu belirleme
            def get_performance_status(win_rate, pnl):
                if win_rate > 60 and pnl > 2:
                    return "🟢 POZİTİF"
                elif win_rate > 45 and pnl > 0:
                    return "🟡 NÖTR" 
                else:
                    return "🔴 NEGATİF"
            
            high_status = get_performance_status(high_stats.get('win_rate', 0), high_stats.get('pnl_percentage', 0))
            medium_status = get_performance_status(medium_stats.get('win_rate', 0), medium_stats.get('pnl_percentage', 0))
            low_status = get_performance_status(low_stats.get('win_rate', 0), low_stats.get('pnl_percentage', 0))
            total_status = get_performance_status(total_stats.get('win_rate', 0), total_stats.get('pnl_percentage', 0))
            
            message = f"""
📊 <b>30 DAKİKALIK PERFORMANS RAPORU</b>
──────────────────────────

🚀 <b>HIGH:</b> 
   📈 {high_stats.get('win_rate', 0):.1f}% | {high_stats.get('pnl_percentage', 0):.2f}%
   🔢 {high_stats.get('total_trades', 0)} işlem
   🎯 {high_status}

⚡ <b>MEDIUM:</b>
   📈 {medium_stats.get('win_rate', 0):.1f}% | {medium_stats.get('pnl_percentage', 0):.2f}%
   🔢 {medium_stats.get('total_trades', 0)} işlem  
   🎯 {medium_status}

🔔 <b>LOW:</b>
   📈 {low_stats.get('win_rate', 0):.1f}% | {low_stats.get('pnl_percentage', 0):.2f}%
   🔢 {low_stats.get('total_trades', 0)} işlem
   🎯 {low_status}

──────────────────────────
💎 <b>TOTAL:</b>
   📈 {total_stats.get('win_rate', 0):.1f}% | {total_stats.get('pnl_percentage', 0):.2f}%
   🔢 {total_stats.get('total_trades', 0)} işlem
   🎯 <b>{total_status}</b>

⏰ <i>{datetime.datetime.now().strftime('%H:%M %d/%m/%Y')}</i>
"""
            
            success = await self._send_message(message)
            if success:
                logger.info("✅ Telegram performans raporu gönderildi")
            else:
                logger.warning("❌ Telegram performans raporu gönderilemedi")
                
        except Exception as e:
            logger.error(f"Telegram performans raporu hazırlama hatası: {e}")

    async def performance_reporting_loop(self, gui_queues: Dict[str, queue.Queue]):
        """30 dakikada bir performans raporu gönder"""
        logger.info("📊 Performans Raporlama Sistemi başlatıldı...")
        
        while self._running:
            try:
                current_time = asyncio.get_event_loop().time()
                
                # 30 dakikada bir rapor gönder
                if current_time - self.last_performance_report >= self.performance_report_interval:
                    if self.is_initialized:
                        # GUI kuyruğuna performans raporu isteği gönder
                        gui_queues["perf_update_queue"].put({"type": "PERFORMANCE_REPORT_REQUEST"})
                    
                    self.last_performance_report = current_time
                
                await asyncio.sleep(60)  # Her dakika kontrol et
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Performans raporlama döngüsü hatası: {e}")
                await asyncio.sleep(60)

    async def stop(self):
        """Botu durdur"""
        self._running = False
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()
        logger.info("Telegram Bot durduruldu.")