# data_handler.py (v10.0 - Memory Leak Düzeltmeleri + Shutdown Protocol)
import asyncio
import json
import logging
import websockets
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK
from typing import List, Set, Dict, Any
from collections import deque
import signal
import atexit

logger = logging.getLogger("data_handler")

class DataHandler:
    """
    Binance Futures WebSocket veri akışını yönetir.
    v9.0: Daha sağlam bağlantı yönetimi ve hata işleme.
    """
    BASE_WS_URL = "wss://fstream.binance.com/stream?streams="

    def __init__(self, raw_ticker_queue, kline_queue, depth_queue, agg_trade_queue):
        self.raw_ticker_queue = raw_ticker_queue
        self.kline_queue = kline_queue
        self.depth_queue = depth_queue
        self.agg_trade_queue = agg_trade_queue
        
        self.watched_symbols: Set[str] = set()
        self.tracked_symbols: Set[str] = set()
        
        # Memory leak önleme: collections.deque ile sabit boyutlu kuyruklar - ORJİNAL DÖNÜLDÜ
        self._ticker_buffer = deque(maxlen=60)   # GERİ ALMA: 30 → 60
        self._kline_buffer = deque(maxlen=30)    # GERİ ALMA: 20 → 30
        self._depth_buffer = deque(maxlen=15)    # GERİ ALMA: 10 → 15
        
        self._lock = asyncio.Lock()
        self._connection = None
        self._running = True
        self._reconnect_delay = 5
        self._listen_task = None
        self._connect_task = None
        
        # Shutdown protocol kayıtları
        self._shutdown_registered = False
        self._shutdown_registered = False
        self._register_shutdown_handlers()
        
        # Ek ticker kuyrukları (SignalTracker vb. için)
        self.additional_ticker_queues: List[asyncio.Queue] = []
    
    @property
    def is_connected(self) -> bool:
        """WebSocket bağlantı durumunu kontrol et"""
        return self._connection is not None and not self._connection.closed

    def add_ticker_queue(self, queue: asyncio.Queue):
        """Ek ticker kuyruğu ekle (Multiple subscribers)"""
        self.additional_ticker_queues.append(queue)
        logger.info(f"DataHandler: Yeni ticker consumer eklendi (Toplam: {1 + len(self.additional_ticker_queues)})")

    async def _send_json_message(self, message: Dict):
        """WebSocket'e güvenli bir şekilde JSON mesajı gönderir."""
        if not self._connection:
            logger.warning(f"Mesaj gönderilemedi (Bağlantı None): {message}")
            return
            
        try:
            await self._connection.send(json.dumps(message))
            logger.debug(f"WebSocket mesajı gönderildi: {message['method']} | {message.get('params', '')}")
        except Exception as e:
            logger.error(f"WebSocket mesaj gönderme hatası: {e}")

    def _put_force(self, queue: asyncio.Queue, item: Any):
        """Kuyruk doluysa en eski veriyi silip yenisini ekler (LIFO/Freshness)"""
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            try:
                queue.get_nowait() # En eskiyi at
                queue.put_nowait(item) # Yeniyi ekle
            except Exception:
                pass

    async def _connect(self):
        """Ana WebSocket bağlantısını kurar ve sürdürür."""
        initial_stream = "!ticker@arr"
        # GERİ ALMA: Program Futures için tasarlanmış!
        uri = f"wss://fstream.binance.com/stream?streams={initial_stream}"
        # Eski: uri = f"wss://stream.binance.com:9443/stream?streams={initial_stream}"
        
        logger.info(f"WebSocket'e bağlanılıyor: {uri}")
        
        while self._running:
            try:
                async with websockets.connect(uri) as websocket:
                    self._connection = websocket
                    self._reconnect_delay = 5
                    logger.info(f"Ana WebSocket'e ({initial_stream}) bağlandı.")
                    
                    # Varsa mevcut abonelikleri yenile
                    if self.watched_symbols:
                        streams = self._get_streams_from_symbols(self.watched_symbols, 'watch')
                        if streams:
                            await self._send_json_message({
                                "method": "SUBSCRIBE",
                                "params": streams,
                                "id": 100
                            })
                            logger.info(f"Mevcut izleme abonelikleri (Kline/Depth) yenilendi: {len(streams)} stream")

                    # Takip edilen sembolleri de yenile (AggTrade) - EKLENDİ
                    if self.tracked_symbols:
                        track_streams = self._get_streams_from_symbols(self.tracked_symbols, 'track')
                        if track_streams:
                            await self._send_json_message({
                                "method": "SUBSCRIBE",
                                "params": track_streams,
                                "id": 101
                            })
                            logger.info(f"Mevcut takip abonelikleri (AggTrade) yenilendi: {len(track_streams)} stream")
                    
                    self._listen_task = asyncio.create_task(self._listen())
                    await self._listen_task
                
            except (ConnectionClosed, ConnectionClosedError, ConnectionClosedOK) as e:
                logger.warning(f"WebSocket bağlantısı kapandı: {e}. Yeniden bağlanılıyor...")
            except asyncio.TimeoutError:
                logger.warning("WebSocket bağlantı zaman aşımı. Yeniden deneniyor...")
            except Exception as e:
                logger.error(f"WebSocket bağlantı hatası: {e}.")
            finally:
                self._connection = None
                if self._running:
                    logger.info(f"{self._reconnect_delay}s sonra yeniden denenecek.")
                    await asyncio.sleep(self._reconnect_delay)
                    self._reconnect_delay = min(self._reconnect_delay * 2, 60)

    async def _listen(self):
        """Gelen mesajları dinler ve ilgili kuyruklara yönlendirir."""
        try:
            while self._running:
                message = await self._connection.recv()
                data = json.loads(message)
                
                # Abonelik yanıtlarını logla (DEBUG)
                if 'stream' not in data:
                    # Abonelik sonucu veya hata mesajı
                    if 'result' in data:
                        logger.debug(f"SUBSCRIBE yanıtı: Başarılı (id={data.get('id')})")
                    elif 'error' in data:
                        logger.warning(f"SUBSCRIBE HATASI: {data.get('error')}")
                    continue

                stream_name = data['stream']
                payload = data['data']

                if stream_name == '!ticker@arr':
                    # DEBUG: Ticker akışını kontrol et (her 50 mesajda bir)
                    if len(self._ticker_buffer) % 50 == 0:
                        logger.info(f"DEBUG: !ticker@arr geldi. Payload boyutu: {len(payload)}. Ek kuyruklar: {len(self.additional_ticker_queues)}")

                    # Memory leak önleme: deque buffer kullan
                    # payload zaten bir liste, direkt kuyruğa koy
                    self._ticker_buffer.append(payload)
                    self._put_force(self.raw_ticker_queue, payload)
                    
                    # Ek kuyruklara da gönder (SignalTracker vb.)
                    for i, q in enumerate(self.additional_ticker_queues):
                        self._put_force(q, payload)
                        # logger.debug(f"DEBUG: Ek kuyruk {i}'ye ticker gönderildi. Size: {q.qsize()}")

                elif '@kline_5m' in stream_name:
                    if 'k' in payload and payload['k']['x']:
                        # Kapalı mum - sessizce işle
                        # Memory leak önleme: deque buffer kullan
                        self._kline_buffer.append(payload)
                        self._put_force(self.kline_queue, payload)
                        # Artık log yok (production modu)
                
                elif '@depth5@100ms' in stream_name:
                    # Memory leak önleme: deque buffer kullan
                    self._depth_buffer.append(payload)
                    self._put_force(self.depth_queue, payload)
                    
                elif '@aggTrade' in stream_name:
                    # DEBUG: Veri akışını kontrol et (INFO seviyesine çekildi)
                    # logger.info(f"DEBUG: DataHandler AggTrade Geldi: {stream_name}") 
                    self._put_force(self.agg_trade_queue, payload)

        except (ConnectionClosed, ConnectionClosedError, ConnectionClosedOK) as e:
            logger.info(f"Dinleyici durdu (Bağlantı kapandı): {e}")
        except asyncio.CancelledError:
            logger.info("Dinleyici iptal edildi.")
        except Exception as e:
            logger.error(f"Dinleme hatası: {e}", exc_info=True)
        finally:
            self._connection = None

    async def run(self):
        """DataHandler'ın ana döngüsü."""
        if not self._connect_task:
            self._connect_task = asyncio.create_task(self._connect())
        
        try:
            await self._connect_task
        except asyncio.CancelledError:
            logger.info("DataHandler.run iptal edildi.")

    def _get_streams_from_symbols(self, symbols: Set[str], stream_type: str) -> List[str]:
        """Verilen sembol listesinden ve tipten stream adları oluşturur."""
        streams = []
        for symbol in symbols:
            s_lower = symbol.lower()
            if stream_type == 'watch':
                streams.append(f"{s_lower}@kline_5m")
                streams.append(f"{s_lower}@depth5@100ms")
            elif stream_type == 'track':
                streams.append(f"{s_lower}@aggTrade")
        return streams

    async def update_subscriptions(self, new_symbols: List[str], force: bool = False):
        """StrategyEngine'den gelen yeni sembollerle kline/depth aboneliklerini günceller."""
        async with self._lock:
            new_symbol_set = set(new_symbols)
            new_symbol_set.add("BTCUSDT")  # BTCUSDT her zaman eklenir
            
            # DEBUG: Gelen sembol sayısı
            logger.info(f"DEBUG: update_subscriptions çağrıldı. Gelen: {len(new_symbols)}, Set: {len(new_symbol_set)}, Mevcut: {len(self.watched_symbols)}")
            
            if not force and new_symbol_set == self.watched_symbols:
                return
            
            symbols_to_add = new_symbol_set - self.watched_symbols
            symbols_to_remove = self.watched_symbols - new_symbol_set
            
            if force:
                symbols_to_add = new_symbol_set
                symbols_to_remove.clear()
            
            if symbols_to_add:
                new_streams = self._get_streams_from_symbols(symbols_to_add, 'watch')
                if new_streams:
                    await self._send_json_message({
                        "method": "SUBSCRIBE",
                        "params": new_streams,
                        "id": 1
                    })
                    logger.info(f"📡 ABONELİK İSTEĞİ GÖNDERİLDİ: {len(new_streams)} stream (Örn: {new_streams[0]})")
                    self.watched_symbols.update(symbols_to_add)

            if symbols_to_remove:
                streams_to_remove = self._get_streams_from_symbols(symbols_to_remove, 'watch')
                if streams_to_remove:
                    await self._send_json_message({
                        "method": "UNSUBSCRIBE",
                        "params": streams_to_remove,
                        "id": 2
                    })
                    self.watched_symbols.difference_update(symbols_to_remove)
            
            logger.info(f"İzleme listesi güncellendi. Aktif: {len(self.watched_symbols)}, Yeni: {len(symbols_to_add)}, Silinen: {len(symbols_to_remove)}")

    async def update_tracker_subscriptions(self, new_symbols: List[str], force: bool = False):
        """SignalTracker'dan gelen yeni sembollerle aggTrade aboneliklerini günceller."""
        async with self._lock:
            new_symbol_set = set(new_symbols)
            
            if force:
                symbols_to_add = new_symbol_set
            else:
                symbols_to_add = new_symbol_set - self.tracked_symbols
            
            if not symbols_to_add:
                return
            
            new_streams = self._get_streams_from_symbols(symbols_to_add, 'track')
            if new_streams:
                await self._send_json_message({
                    "method": "SUBSCRIBE",
                    "params": new_streams,
                    "id": 3
                })
                self.tracked_symbols.update(symbols_to_add)
                logger.info(f"Takip listesi (@aggTrade) güncellendi. Yeni: {symbols_to_add}")

    def _register_shutdown_handlers(self):
        """Shutdown signal ve atexit handler'larını kaydet"""
        if self._shutdown_registered:
            return
        
        def signal_handler(signum, frame):
            logger.info(f"Shutdown signal alındı: {signum}")
            self.stop()
        
        def atexit_handler():
            logger.info("Atexit handler çalıştı - temizlik yapılıyor...")
            self.stop()
        
        # Signal handler'ları kaydet
        try:
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
        except (ValueError, OSError) as e:
            logger.warning(f"Signal handler kaydedilemedi (Windows?): {e}")
        
        # Atexit handler'ı kaydet
        atexit.register(atexit_handler)
        
        self._shutdown_registered = True
        logger.debug("Shutdown handlers kaydedildi")

    def stop(self):
        """Tüm asenkron görevleri durdurur ve zombie process'leri temizler."""
        if not self._running:
            return
        
        self._running = False
        logger.info("DataHandler durduruluyor...")
        
        # Tüm task'ları iptal et (async context dışında sadece cancel yap)
        if self._listen_task and not self._listen_task.done():
            self._listen_task.cancel()
        
        if self._connect_task and not self._connect_task.done():
            self._connect_task.cancel()
        
        # WebSocket bağlantısını kapat (async context dışında sadece None yap)
        if self._connection:
            self._connection = None
        
        # Buffer'ları temizle
        self._ticker_buffer.clear()
        self._kline_buffer.clear()
        self._depth_buffer.clear()
        
        logger.info("DataHandler başarıyla durduruldu")