import asyncio
import logging
import pandas as pd
import queue
from typing import Dict, Any, List, Optional
import datetime
import websockets
import json
import time

from data_handler import DataHandler

# NEXUS AI entegrasyonu
try:
    from nexus_ai import get_nexus_ai, NexusAI
    NEXUS_AI_AVAILABLE = True
except ImportError:
    NEXUS_AI_AVAILABLE = False

logger = logging.getLogger("signal_tracker")

class SignalTracker:
    """
    Üretilen sinyalleri canlı fiyat akışıyla takip eder.
    v2.0: Bağımsız WebSocket bağlantısı ile PnL takibi garantiye alındı.
          DataHandler limitlerinden etkilenmez.
    """

    def __init__(self, data_handler: DataHandler, agg_trade_queue: asyncio.Queue, 
                 new_signal_queue: asyncio.Queue, gui_queues: Dict[str, queue.Queue],
                 initial_open_signals: List[Dict], learning_callback=None,
                 raw_ticker_queue: asyncio.Queue = None):
        
        self.data_handler = data_handler
        self.raw_ticker_queue = raw_ticker_queue  # V3: Ana ticker kuyruğunu kullan
        self.new_signal_queue = new_signal_queue
        
        self.gui_queues = gui_queues
        self.learning_callback = learning_callback
        
        self.open_positions: Dict[str, List[Dict]] = {}
        self._running = True
        self._tasks: List[asyncio.Task] = []
        
        self._loop = None
        
        # Trailing Stop ve Partial TP durumlarını takip eden sözlükler
        self.trailing_stops: Dict[int, Dict[str, Any]] = {} 
        self.partial_tp_status: Dict[int, Dict[str, Any]] = {} 
        
        # WATCHDOG: Son fiyat verisi zamanı
        self.last_trade_time = datetime.datetime.now()
        
        # WebSocket
        self.ws_connection = None
        self._current_tracked_symbols = set()  # Şu an takip edilen semboller
        
        # FIX: Yeni sinyal geldiğinde anında uyan (latency fix)
        self._new_signal_event = asyncio.Event()
        
        # NEXUS AI entegrasyonu
        self.nexus_ai: Optional[NexusAI] = None
        self.ai_exit_check_interval = 60
        self.last_ai_exit_checks: Dict[int, float] = {}
        self._init_nexus_ai()
        
        self._load_initial_signals(initial_open_signals)
        
        
    def _load_initial_signals(self, signals: List[Dict]):
        logger.info(f"Veritabanından {len(signals)} adet açık sinyal yükleniyor...")
        for signal in signals:
            symbol = signal.get('symbol')
            if not symbol: continue
                
            if symbol not in self.open_positions:
                self.open_positions[symbol] = []
            
            self.open_positions[symbol].append(signal)
        
        if self.open_positions:
            symbols = list(self.open_positions.keys())
            logger.info(f"Takip edilecek mevcut semboller: {symbols}")
            # Başlangıçta mevcut sinyaller için abonelik başlat (Async olmadığı için create_task)
            if hasattr(self.data_handler, 'update_tracker_subscriptions'):
                asyncio.create_task(self.data_handler.update_tracker_subscriptions(symbols))
    
    def _init_nexus_ai(self):
        """NEXUS AI modülünü başlat"""
        if not NEXUS_AI_AVAILABLE:
            return
        try:
            with open('config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
            ai_config = config.get('ai_settings', {})
            if ai_config.get('enabled') and ai_config.get('groq_api_key'):
                self.nexus_ai = get_nexus_ai(ai_config)
                logger.info("🧠 SignalTracker: NEXUS AI Çıkış Analizi aktif")
        except Exception as e:
            logger.warning(f"NEXUS AI başlatma hatası: {e}")
    
    def _check_ai_exit_recommendation_sync(self, signal: Dict, current_price: float, 
                                           current_pnl_pct: float) -> Optional[str]:
        """SENKRON AI çıkış analizi"""
        if not self.nexus_ai: return None
        
        signal_id = signal['id']
        current_time = datetime.datetime.now().timestamp()
        
        last_check = self.last_ai_exit_checks.get(signal_id, 0)
        if current_time - last_check < self.ai_exit_check_interval:
            return None
        
        self.last_ai_exit_checks[signal_id] = current_time
        
        try:
            position_data = {
                'symbol': signal['symbol'],
                'signal_type': signal['signal_type'],
                'entry_price': signal['entry_price'],
                'tp_price': signal['tp_price'],
                'sl_price': signal['sl_price'],
                'current_pnl_pct': current_pnl_pct
            }
            ai_result = self.nexus_ai.analyze_exit_sync(position_data, current_price)
            if ai_result.get('exit', False):
                reason = ai_result.get('reason', 'AI recommendation')
                logger.info(f"🧠 NEXUS AI ÇIKIŞ ÖNERİSİ: {signal['symbol']} | {reason}")
                return f"AI EXIT ({reason[:20]})"
            return None
        except Exception as e:
            return None

    def _send_to_gui(self, queue_name: str, data: Any):
        try:
            self.gui_queues[queue_name].put(data)
        except Exception:
            pass

    async def _handle_new_signals(self):
        """Yeni sinyalleri kuyruktan al ve takip listesine ekle"""
        while self._running:
            try:
                signal_data = await self.new_signal_queue.get()
                symbol = signal_data.get('symbol')
                signal_id = signal_data.get('id')
                
                if not symbol or not signal_id: continue
                
                if symbol not in self.open_positions:
                    self.open_positions[symbol] = []
                
                if any(s['id'] == signal_id for s in self.open_positions[symbol]):
                    continue

                self.open_positions[symbol].append(signal_data)
                
                logger.info(f"YENİ SİNYAL TAKİBE ALINDI (ID: {signal_id}): {symbol}")
                
                # FIX: Broadcast stream'e SUBSCRIBE gerekmez, sadece event set et
                self._new_signal_event.set()
                
                # Ayrıca DataHandler'a bu sembolü takibe almasını söyle (aggTrade için)
                if self.data_handler:
                    asyncio.create_task(self.data_handler.update_tracker_subscriptions([symbol]))
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Yeni sinyal işleme hatası: {e}")

    # FIX: Broadcast stream (!miniTicker@arr) için SUBSCRIBE gerekmez
    # Bu metod artık kullanılmıyor - broadcast tüm sembolleri otomatik gönderir

    async def _tracker_websocket_loop(self):
        """
        V3: Ayrı WebSocket yerine data_handler'ın raw_ticker_queue'sunu dinle.
        Bu yaklaşım daha güvenilir çünkü ana WebSocket zaten çalışıyor.
        """
        logger.info("📡 Tracker Ticker Dinleyicisi Başlatılıyor (Queue Modu)...")
        
        while self._running:
            try:
                # Pozisyon yoksa event bekle
                if not self.open_positions:
                    logger.debug("Tracker: Takip edilecek sembol yok, event bekleniyor...")
                    await self._new_signal_event.wait()
                    self._new_signal_event.clear()
                    continue
                
                # raw_ticker_queue varsa onu kullan, yoksa fallback olarak ayrı WS aç
                if self.raw_ticker_queue:
                    await self._consume_ticker_queue()
                else:
                    # Fallback: Eski WebSocket yaklaşımı
                    await self._fallback_websocket_loop()
                    
            except Exception as e:
                logger.error(f"Tracker döngü hatası: {e}")
                await asyncio.sleep(3)
    
    async def _consume_ticker_queue(self):
        """Ana ticker kuyruğundan veri oku ve pozisyonları güncelle"""
        logger.info("✅ SignalTracker: Ana Ticker Kuyruğuna Bağlandı (Queue Modu)")
        
        while self._running and self.open_positions:
            try:
                # Queue'dan veri al (timeout ile)
                try:
                    ticker_list = await asyncio.wait_for(
                        self.raw_ticker_queue.get(), 
                        timeout=5.0
                    )
                except asyncio.TimeoutError:
                    # Queue boş - ana WebSocket kopmuş olabilir
                    continue
                
                # ticker_list bir liste (tüm sembollerin ticker'ları)
                if isinstance(ticker_list, list):
                    # DEBUG: Her 100 batch'te bir açık pozisyonları ve gelen sembolleri logla
                    batch_count = getattr(self, '_batch_count', 0) + 1
                    self._batch_count = batch_count
                    
                    if batch_count % 100 == 1:
                        incoming_symbols = [t.get('s') for t in ticker_list[:10]]  # İlk 10
                        # logger.debug(f"DEBUG MATCH: Açık pozisyonlar: {list(self.open_positions.keys())} | Gelen örnek: {incoming_symbols}")
                    
                    match_count = 0
                    for ticker in ticker_list:
                        symbol = ticker.get('s')
                        if symbol and symbol in self.open_positions:
                            # Ticker formatını dönüştür
                            self._process_main_ticker(ticker)
                            match_count += 1
                    
                    if match_count > 0:
                        logger.debug(f"DEBUG: {match_count} sembol eşleşti ve güncellendi.")
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Ticker queue işleme hatası: {e}")
                await asyncio.sleep(1)

    async def _consume_agg_trade_queue(self):
        """DataHandler'dan gelen aggTrade verilerini işle (Yedek/Hızlı Veri Kaynağı)"""
        logger.info("✅ SignalTracker: AggTrade Kuyruğu Dinleniyor...")
        
        while self._running:
            try:
                if not self.open_positions:
                    await asyncio.sleep(1)
                    continue
                    
                # 1. En az bir veri gelmesini bekle
                first_trade = await self.agg_trade_queue.get()
                
                # 2. Kuyrukta birikmiş diğer verileri de çek (Conflation - Sıkıştırma)
                # Amacımız: 1000 tane trade geldiyse, tek tek işlemek yerine, 
                # her sembol için sadece EN SON gelen fiyatı almak. Bu GECİKMEYİ SIFIRLAR.
                latest_trades = {}
                
                # İlk veriyi kaydet
                s = first_trade.get('s')
                if s: latest_trades[s] = first_trade
                
                # Kuyruğun geri kalanını boşalt
                try:
                    while not self.agg_trade_queue.empty():
                        trade = self.agg_trade_queue.get_nowait()
                        s = trade.get('s')
                        if s: latest_trades[s] = trade
                except Exception: pass
                
                # 3. Sadece en güncel fiyatları işle
                for symbol, trade in latest_trades.items():
                    price = trade.get('p')
                    if symbol and price and symbol in self.open_positions:
                        fake_trade = {
                            's': symbol,
                            'p': price,
                            'T': trade.get('T', int(datetime.datetime.now().timestamp() * 1000))
                        }
                        self._process_trade_update(fake_trade)

                # CPU'ya nefes aldır (Event loop bloklanmasın)
                await asyncio.sleep(0.01)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                # logger.error(f"AggTrade işleme hatası: {e}")
                await asyncio.sleep(0.1)
    
    def _process_main_ticker(self, ticker: Dict):
        """Ana ticker verisini işle (!ticker@arr formatı)"""
        try:
            symbol = ticker.get('s')
            close_price = ticker.get('c')  # Current close price
            
            if not symbol or not close_price:
                return
            
            # Watchdog güncelle
            self.last_trade_time = datetime.datetime.now()
            
            # Trade formatına dönüştür
            fake_trade = {
                's': symbol,
                'p': close_price,
                'T': int(datetime.datetime.now().timestamp() * 1000)
            }
            self._process_trade_update(fake_trade)
            
        except Exception as e:
            logger.error(f"Main ticker işleme hatası: {e}")
    
    async def _fallback_websocket_loop(self):
        """Fallback: raw_ticker_queue yoksa ayrı WebSocket kullan"""
        uri = "wss://fstream.binance.com/ws/!miniTicker@arr"
        
        try:
            logger.info(f"📡 Tracker WebSocket Bağlanıyor: !miniTicker@arr (Fallback)")
            
            async with websockets.connect(uri, ping_interval=20, ping_timeout=10) as ws:
                self.ws_connection = ws
                logger.info(f"✅ SignalTracker: miniTicker Akışına Bağlandı (Fallback)")
                
                while self._running and self.open_positions:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        data = json.loads(msg)
                        
                        if isinstance(data, list):
                            for ticker in data:
                                symbol = ticker.get('s')
                                if symbol and symbol in self.open_positions:
                                    self._process_ticker_update(ticker)
                                    
                    except asyncio.TimeoutError:
                        logger.warning("⚠️ Fallback WS Timeout")
                        break
                        
        except Exception as e:
            logger.error(f"Fallback WS Hatası: {e}")
            self.ws_connection = None
            await asyncio.sleep(3)

    def _process_ticker_update(self, ticker: Dict):
        """miniTicker verisini işle ve mevcut trade update mantığına gönder"""
        try:
            # miniTicker formatı: {'e': '24hrMiniTicker', 's': 'BTCUSDT', 'c': '42000.00', ...}
            symbol = ticker.get('s')
            close_price = ticker.get('c')  # Current close price
            
            if not symbol or not close_price:
                return
            
            # aggTrade formatına dönüştür (mevcut _process_trade_update ile uyumlu)
            fake_trade = {
                's': symbol,
                'p': close_price,
                'T': int(datetime.datetime.now().timestamp() * 1000)
            }
            self._process_trade_update(fake_trade)
            
        except Exception as e:
            logger.error(f"Ticker update hatası: {e}")

    def _process_trade_update(self, trade: Dict):
        """Gelen trade verisini işle (PnL, Exit vb.)"""
        try:
            self.last_trade_time = datetime.datetime.now()
            
            symbol = trade.get('s')
            price_str = trade.get('p')
            
            if not symbol or not price_str: return
            
            price = float(price_str)
            if price == 0: return
            
            if symbol not in self.open_positions: return
            
            signals = self.open_positions[symbol]
            positions_to_close = []
            
            for signal in signals:
                status_to_set = None
                signal_id = signal['id']
                signal_type = signal['signal_type']
                tp = signal['tp_price']
                sl = signal['sl_price']
                entry = signal['entry_price']
                
                # FIX: ZeroDivisionError koruması
                if entry == 0 or entry is None:
                    logger.warning(f"⚠️ {symbol} için entry_price sıfır/None! Sinyal atlanıyor.")
                    continue
                
                # PnL
                if signal_type == "BUY":
                    current_pnl_pct = ((price - entry) / entry) * 100
                else:
                    current_pnl_pct = ((entry - price) / entry) * 100
                
                # --- ÇIKIŞ MEKANİZMALARI ---
                
                # 1. TIME-BASED EXIT
                try:
                    sig_time = signal.get('timestamp')
                    if sig_time:
                        if isinstance(sig_time, str):
                            sig_time = pd.to_datetime(sig_time)
                        if isinstance(sig_time, pd.Timestamp):
                            sig_time = sig_time.to_pydatetime()
                        if sig_time.tzinfo is None:
                            sig_time = sig_time.replace(tzinfo=datetime.timezone.utc)
                        
                        now = datetime.datetime.now(datetime.timezone.utc)
                        duration_mins = (now - sig_time).total_seconds() / 60
                        
                        if duration_mins > 15 and duration_mins <= 25 and -0.2 < current_pnl_pct < 0.2:
                            status_to_set = "TIMEOUT (Stagnant)"
                        elif duration_mins > 25 and -0.5 < current_pnl_pct < 0.3:
                            status_to_set = "TIMEOUT (Force Close)"
                            
                except Exception:
                    pass
                
                # 2. STEPPED TRAILING STOP
                stepped_enabled = signal.get('stepped_trailing_enabled', False)
                if stepped_enabled:
                    try:
                        # Pre-parsed listeyi kullan, yoksa fallback yap
                        levels = signal.get('stepped_levels_list')
                        if not levels:
                            levels_str = signal.get('stepped_levels', "1.0, 1.2, 1.5")
                            levels = sorted([float(x.strip()) for x in levels_str.split(',') if x.strip()])
                            signal['stepped_levels_list'] = levels # Cache it
                        
                        if signal_id not in self.trailing_stops:
                            self.trailing_stops[signal_id] = {'highest_level': 0.0}
                        
                        tracker = self.trailing_stops[signal_id]
                        
                        for i, level in enumerate(levels):
                            if current_pnl_pct >= level and level > tracker['highest_level']:
                                tracker['highest_level'] = level
                                
                                if signal_type == "BUY":
                                    signal['tp_price'] = entry * (1 + level / 100)
                                    tp = signal['tp_price']
                                    if i == 0: 
                                        signal['sl_price'] = entry * 1.001
                                        sl = signal['sl_price']
                                else:
                                    signal['tp_price'] = entry * (1 - level / 100)
                                    tp = signal['tp_price']
                                    if i == 0: 
                                        signal['sl_price'] = entry * 0.999
                                        sl = signal['sl_price']
                                        
                                logger.info(f"🎯 STEPPED TP: {symbol} | Yeni hedef: %{level}")
                    except Exception: pass

                # 3. NORMAL TRAILING STOP
                trailing_enabled = signal.get('trailing_stop_enabled', False)
                if not stepped_enabled and trailing_enabled and current_pnl_pct > signal.get('trailing_stop_activation', 0.5):
                    trailing_dist = signal.get('trailing_stop_distance', 0.3)
                    if signal_id not in self.trailing_stops:
                        if signal_type == "BUY":
                            self.trailing_stops[signal_id] = {'highest_price': price, 'stop_price': price * (1 - trailing_dist/100)}
                        else:
                            self.trailing_stops[signal_id] = {'lowest_price': price, 'stop_price': price * (1 + trailing_dist/100)}
                    else:
                        trail = self.trailing_stops[signal_id]
                        if signal_type == "BUY":
                            if price > trail['highest_price']:
                                trail['highest_price'] = price
                                trail['stop_price'] = price * (1 - trailing_dist/100)
                            if price <= trail['stop_price']:
                                status_to_set = "SUCCESS (Trailing Stop)"
                        else:
                            if price < trail['lowest_price']:
                                trail['lowest_price'] = price
                                trail['stop_price'] = price * (1 + trailing_dist/100)
                            if price >= trail['stop_price']:
                                status_to_set = "SUCCESS (Trailing Stop)"

                # 4. PARTIAL TP
                display_pnl = current_pnl_pct
                partial_tps = signal.get('partial_tps', [])
                if partial_tps:
                    if signal_id not in self.partial_tp_status:
                        self.partial_tp_status[signal_id] = {'closed_percent': 0.0, 'closed_pnl_accumulated': 0.0, 'levels_hit': []}
                    
                    ps = self.partial_tp_status[signal_id]
                    for tp_level in partial_tps:
                        lvl_price = tp_level['price']
                        if lvl_price not in ps['levels_hit']:
                            hit = (signal_type == "BUY" and price >= lvl_price) or (signal_type == "SELL" and price <= lvl_price)
                            if hit:
                                ps['closed_pnl_accumulated'] += tp_level.get('target', 0.0) * (tp_level['percent'] / 100.0)
                                ps['closed_percent'] += tp_level['percent']
                                ps['levels_hit'].append(lvl_price)
                                logger.info(f"💰 PARTIAL TP: {symbol} | Hedef: %{tp_level.get('target',0)}")
                                if ps['closed_percent'] >= 100: status_to_set = "SUCCESS (TP - All Levels)"
                    
                    if ps['closed_percent'] > 0:
                        remaining_pct = 100.0 - ps['closed_percent']
                        display_pnl = ps['closed_pnl_accumulated'] + (current_pnl_pct * (remaining_pct / 100.0))

                now_ts = datetime.datetime.now().timestamp()

                # GUI UPDATE (Hız Sınırı: Saniyede 1 güncelleme)
                try:
                    last_gui = signal.get('last_gui_update', 0)
                    if now_ts - last_gui > 0.3: # Daha akıcı (0.3sn)
                        gui_data = {"id": signal_id, "pnl_pct": display_pnl, "current_price": price, "pnl": 0.0}
                        self._send_to_gui("tracker_gui_update", gui_data)
                        signal['last_gui_update'] = now_ts
                except Exception as e:
                    logger.error(f"GUI Update Hatasi: {e}")

                # 5. NEXUS AI EXIT (Smart Pre-Filter & Throttling)
                if status_to_set is None and self.nexus_ai:
                    last_ai = signal.get('last_ai_check', 0)
                    
                    # Ön Koşul Kontrolü (Gereksiz API kullanımını önlemek için)
                    should_ask_ai = False
                    time_since_last = now_ts - last_ai
                    
                    # 1. Kritik PnL Durumu (%1.5 üstü - Ciddi Kar/Zarar)
                    if abs(current_pnl_pct) > 1.5: 
                        if time_since_last > 120.0: should_ask_ai = True # Kritikse 2 dakikada bir sor
                        
                    # 2. Bekleme Süresi (Pozisyon çok uzadıysa sor)
                    elif time_since_last > 600.0: # 10 dakikada bir (Stagnant)
                         should_ask_ai = True
                         
                    # 3. İlk kez sor
                    elif last_ai == 0:
                        should_ask_ai = True

                    if should_ask_ai:
                        # AI'ya danış
                        try:
                            ai_exit = self._check_ai_exit_recommendation_sync(signal, price, current_pnl_pct)
                            if ai_exit: status_to_set = ai_exit
                            signal['last_ai_check'] = now_ts
                        except Exception:
                            # Hata alırsa (Rate limit vb) süreyi güncelle ki sürekli denemesin
                            signal['last_ai_check'] = now_ts + 60.0 # 1 dk ceza

                # 6. BASIC TP/SL
                if status_to_set is None:
                    if signal_type == "BUY":
                        if price >= tp: status_to_set = "SUCCESS (TP)"
                        elif price <= sl: status_to_set = "FAILED (SL)"
                    else:
                        if price <= tp: status_to_set = "SUCCESS (TP)"
                        elif price >= sl: status_to_set = "FAILED (SL)"

                # KAPANIŞ
                if status_to_set:
                    positions_to_close.append(signal)
                    final_pnl = display_pnl
                    
                    logger.info(f"🎉 SİNYAL KAPANDI: {symbol} | {status_to_set} | PnL: {final_pnl:.2f}%")
                    
                    update_data = {
                        "id": signal_id,
                        "status": status_to_set,
                        "close_time": pd.to_datetime(trade.get('T'), unit='ms').to_pydatetime(),
                        "close_price": price,
                        "pnl_percentage": final_pnl
                    }
                    self._send_to_gui("db_update_queue", update_data)
                    
                    if self.learning_callback:
                        try:
                            # TIMEOUT durumlarını da öğren (stagnant pattern'lerden kaçın)
                            if "TIMEOUT" in status_to_set:
                                result = "TIMEOUT"  # Yeni: TIMEOUT ayrı kategori
                                pnl_to_send = -1.0  # TIMEOUT = -1% ceza olarak öğret
                            elif final_pnl > 0:
                                result = "WIN"
                                pnl_to_send = final_pnl
                            else:
                                result = "LOSS"
                                pnl_to_send = final_pnl
                            
                            self.learning_callback(
                                symbol=symbol,
                                result=result,
                                pnl_pct=pnl_to_send,
                                confidence=signal.get('confidence', 0.5),
                                quality_score=signal.get('quality_score', 50.0),
                                features=signal.get('features', {}),
                                type="SHADOW" if signal.get('is_shadow') else "REAL"
                            )
                        except: pass
            
            for p in positions_to_close:
                try: self.open_positions[symbol].remove(p)
                except: pass
            
            if symbol in self.open_positions and not self.open_positions[symbol]:
                del self.open_positions[symbol]

        except Exception as e:
            logger.error(f"Trade process error: {e}")

    async def _status_reporter(self):
        while self._running:
            try:
                await asyncio.sleep(60)
                if self.open_positions:
                    sec_since = (datetime.datetime.now() - self.last_trade_time).total_seconds()
                    icon = "🟢" if sec_since < 30 else "🔴"
                    logger.info(f"🔄 RAPOR: {len(self.open_positions)} sembol takipte. Veri Akışı: {icon} ({sec_since:.1f}s)")
                    if sec_since > 60:
                        logger.critical("⚠️ Fiyat verisi gelmiyor! Bağlantı kontrol edilecek.")
            except asyncio.CancelledError: break

    async def run(self):
        logger.info("Sinyal Takipçisi başlatıldı (v2.0 Bağımsız Socket)...")
        self._loop = asyncio.get_running_loop()
        
        # FIX: Başlangıçta mevcut sinyaller için aggTrade aboneliği başlat
        if self.open_positions and hasattr(self.data_handler, 'update_tracker_subscriptions'):
             logger.info("Mevcut sinyaller için aggTrade aboneliği başlatılıyor (Bağlantı bekleniyor)...")
             # Bağlantı kurulana kadar bekle (max 10 sn)
             for _ in range(10):
                 if getattr(self.data_handler, 'is_connected', False):
                     break
                 await asyncio.sleep(1)
                 
             if getattr(self.data_handler, 'is_connected', False):
                 await self.data_handler.update_tracker_subscriptions(list(self.open_positions.keys()), force=True)
             else:
                 logger.warning("⚠️ SignalTracker: DataHandler bağlanamadı, abonelik ertelendi.")
        
        self._tasks = [
            asyncio.create_task(self._handle_new_signals()),
            asyncio.create_task(self._tracker_websocket_loop()), # Ana WS Loop
            asyncio.create_task(self._consume_agg_trade_queue()), # Yedek AggTrade Loop
            asyncio.create_task(self._status_reporter())
        ]
        
        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            logger.info("SignalTracker durduruluyor...")

    async def stop(self):
        self._running = False
        if self.ws_connection:
            await self.ws_connection.close()
        for task in self._tasks:
            if not task.done(): task.cancel()