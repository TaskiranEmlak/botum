# backend.py (v10.0 - Shutdown Protocol ile Optimize Edilmiş)
import asyncio
import logging
import queue
from typing import Dict, List
import datetime
import signal
import atexit

from data_handler import DataHandler
from strategy_engine import StrategyEngine
from signal_tracker import SignalTracker
from telegram_bot import TelegramBot

logger = logging.getLogger("backend")

async def _forward_signals_to_db(
    async_db_queue: asyncio.Queue, 
    sync_gui_queue: queue.Queue,
    loop: asyncio.AbstractEventLoop
):
    """(KÖPRÜ 1) StrategyEngine'den gelen sinyali app.py'ye iletir."""
    logger.info("Sinyal İletici (Strateji -> GUI/DB) başlatıldı.")
    while True:
        try:
            signal_data = await async_db_queue.get()
            loop.call_soon_threadsafe(sync_gui_queue.put, signal_data)
        except asyncio.CancelledError:
            logger.info("Sinyal İletici (Strateji -> GUI/DB) durduruluyor.")
            break
        except Exception as e:
            logger.error(f"Sinyal (DB'ye) iletim hatası: {e}")

async def _forward_signals_to_tracker(
    sync_gui_queue: queue.Queue, 
    async_tracker_queue: asyncio.Queue,
    loop: asyncio.AbstractEventLoop
):
    """(KÖPRÜ 2) app.py'den gelen sinyali SignalTracker'a iletir."""
    logger.info("Sinyal İletici (GUI/DB -> Takipçi) başlatıldı.")
    while True:
        try:
            if hasattr(asyncio, 'to_thread'):
                signal_data_with_id = await asyncio.to_thread(sync_gui_queue.get)
            else:
                signal_data_with_id = await loop.run_in_executor(None, sync_gui_queue.get)
            
            await async_tracker_queue.put(signal_data_with_id)
        except asyncio.CancelledError:
            logger.info("Sinyal İletici (GUI/DB -> Takipçi) durduruluyor.")
            break
        except Exception as e:
            logger.error(f"Sinyal (Takipçiye) iletim hatası: {e}")

async def _handle_telegram_messages(
    sync_gui_queue: queue.Queue,
    telegram_bot: TelegramBot,
    loop: asyncio.AbstractEventLoop
):
    """(KÖPRÜ 3) Telegram mesajlarını işler"""
    logger.info("Telegram İletişim Köprüsü başlatıldı.")
    while True:
        try:
            if hasattr(asyncio, 'to_thread'):
                telegram_data = await asyncio.to_thread(sync_gui_queue.get)
            else:
                telegram_data = await loop.run_in_executor(None, sync_gui_queue.get)
            
            message_type = telegram_data.get('type')
            data = telegram_data.get('data', {})
            
            if message_type == 'NEW_SIGNAL':
                await telegram_bot.send_signal_message(data)
            elif message_type == 'TRADE_RESULT':
                await telegram_bot.send_trade_result(data)
            elif message_type == 'PERFORMANCE_REPORT':
                await telegram_bot.send_performance_report(data)
                
        except asyncio.CancelledError:
            logger.info("Telegram İletişim Köprüsü durduruluyor.")
            break
        except Exception as e:
            logger.error(f"Telegram mesaj işleme hatası: {e}")

def start_backend_worker(gui_queues: Dict[str, queue.Queue], open_signals: List[Dict]):
    """
    Bu fonksiyon, ayrı bir Thread'de çalışacak ve tüm 'asyncio' (asenkron)
    motoru başlatacaktır.
    """
    logger.info("🤖 Arka Plan (Asyncio) Motoru başlatılıyor...")
    
    # Shutdown flag
    _shutdown_requested = False
    _backend_components = {'data_handler': None, 'strategy_engine': None, 
                          'signal_tracker': None, 'telegram_bot': None}
    
    def signal_handler(signum, frame):
        nonlocal _shutdown_requested
        logger.info(f"Backend shutdown signal alındı: {signum}")
        _shutdown_requested = True
        # Tüm component'leri durdur
        for component_name, component in _backend_components.items():
            if component:
                try:
                    if hasattr(component, 'stop'):
                        if asyncio.iscoroutinefunction(component.stop):
                            # Async stop için event loop gerekli
                            pass
                        else:
                            component.stop()
                except Exception as e:
                    logger.error(f"{component_name} durdurma hatası: {e}")
    
    def atexit_handler():
        logger.info("Backend atexit handler çalıştı - temizlik yapılıyor...")
        signal_handler(None, None)
    
    # Signal handler'ları kaydet (Sadece ana thread'de çalışır)
    import threading
    if threading.current_thread() is threading.main_thread():
        try:
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
        except (ValueError, OSError) as e:
            logger.warning(f"Backend signal handler kaydedilemedi (Windows?): {e}")
    else:
        logger.info("Backend thread içinde çalışıyor, signal handler atlanıyor.")
    
    # Atexit handler'ı kaydet
    atexit.register(atexit_handler)

    async def main_async_loop():
        loop = asyncio.get_running_loop()

        # 1. Asenkron (iç) kuyrukları oluştur - MAXSIZE EKLENDİ (Memory Leak Önlemi)
        raw_ticker_queue_async = asyncio.Queue(maxsize=1000)  # StrategyEngine için
        
        # FIX: SignalTracker için AYRI kuyruk (Race condition önleme)
        tracker_ticker_queue_async = asyncio.Queue(maxsize=1000)  
        
        kline_queue_async = asyncio.Queue(maxsize=2000)       # Kline için geniş sınır
        depth_queue_async = asyncio.Queue(maxsize=500)        # Depth için sınır
        agg_trade_queue_async = asyncio.Queue(maxsize=5000)   # AggTrade için geniş sınır
        
        new_signal_to_db_async = asyncio.Queue(maxsize=500)   # Sinyal queue'ları
        new_signal_to_tracker_async = asyncio.Queue(maxsize=500)

        # 2. Telegram Bot'u başlat
        telegram_bot = TelegramBot()
        telegram_init_success = await telegram_bot.initialize()
        if telegram_init_success:
            logger.info("✅ Telegram Bot başlatıldı")
        else:
            logger.warning("❌ Telegram Bot başlatılamadı, mesajlar gönderilmeyecek")

        # 3. Motor modüllerini başlat
        data_handler = DataHandler(
            raw_ticker_queue=raw_ticker_queue_async,
            kline_queue=kline_queue_async,
            depth_queue=depth_queue_async,
            agg_trade_queue=agg_trade_queue_async
        )
        
        # FIX: SignalTracker kuyruğunu kaydet
        data_handler.add_ticker_queue(tracker_ticker_queue_async)
        
        _backend_components['data_handler'] = data_handler
        
        strategy_engine = StrategyEngine(
            data_handler=data_handler, 
            raw_ticker_queue=raw_ticker_queue_async,
            kline_queue=kline_queue_async,
            depth_queue=depth_queue_async,
            gui_queues=gui_queues, 
            new_signal_db_queue=new_signal_to_db_async
        )
        _backend_components['strategy_engine'] = strategy_engine
        
        signal_tracker = SignalTracker(
            data_handler=data_handler,
            agg_trade_queue=agg_trade_queue_async,
            new_signal_queue=new_signal_to_tracker_async, 
            gui_queues=gui_queues,
            initial_open_signals=open_signals,
            learning_callback=strategy_engine._record_trade_result,  # Self-Learning Engine bağlantısı
            raw_ticker_queue=tracker_ticker_queue_async  # V3: Kendi KİŞİSEL kuyruğunu kullan
        )
        _backend_components['signal_tracker'] = signal_tracker
        _backend_components['telegram_bot'] = telegram_bot
        
        # 4. Data Handler'ı başlat
        data_handler_task = asyncio.create_task(data_handler.run())
        
        # 5. Motoru hazırla
        logger.info("Data Handler başlatıldı, WebSocket bağlantısı için 3sn bekleniyor...")
        await asyncio.sleep(3)
        
        init_success = await strategy_engine.initialize()
        if not init_success:
            logger.critical("❌ Motor başlatılamadı! Data Handler durduruluyor...")
            gui_queues["focus"].put({"status": "HATA: Motor başlatılamadı. Logları kontrol edin."})
            
            data_handler.stop()
            try:
                await asyncio.wait_for(data_handler_task, timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("Data Handler kapatılamadı (timeout).")
            return

        logger.info("✅ Motor (Asyncio) başarıyla başlatıldı. Canlı yayına geçiliyor...")
        gui_queues["focus"].put({"status": "MOTOR AKTİF (v9.0 Optimize)"})

        # 6. Tüm asenkron görevleri listeye ekle ve paralel çalıştır
        tasks = [
            data_handler_task,
            asyncio.create_task(strategy_engine.run_live_processing()),
            asyncio.create_task(signal_tracker.run()),
            
            # Köprü görevleri
            asyncio.create_task(_forward_signals_to_db(
                new_signal_to_db_async, 
                gui_queues["db_signal_queue"],
                loop
            )),
            asyncio.create_task(_forward_signals_to_tracker(
                gui_queues["tracker_start_queue"],
                new_signal_to_tracker_async,
                loop
            )),
            
            # Telegram İletişim Köprüsü
            asyncio.create_task(_handle_telegram_messages(
                gui_queues["telegram_queue"],
                telegram_bot,
                loop
            )),
            
            # Performans Raporlama Görevi
            asyncio.create_task(telegram_bot.performance_reporting_loop(gui_queues)),
        ]
        
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Arka Plan (Asyncio) Motoru durduruluyor...")
        finally:
            # Modülleri düzgünce durdur
            await strategy_engine.stop()
            await signal_tracker.stop()
            data_handler.stop()
            await telegram_bot.stop()
            logger.info("Arka Plan (Asyncio) Motoru başarıyla kapatıldı.")

    try:
        asyncio.run(main_async_loop())
    except Exception as e:
        logger.exception(f"Arka plan motorunda kritik çökme: {e}")