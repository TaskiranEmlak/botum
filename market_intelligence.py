# market_intelligence.py - Gelişmiş Piyasa İstihbaratı Modülü
# v1.0 - Funding Rate, Open Interest, Long/Short Ratio, Fear & Greed

import logging
import aiohttp
import asyncio
import time
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

logger = logging.getLogger("market_intelligence")

@dataclass
class MarketIntelligence:
    """Piyasa istihbarat verileri"""
    symbol: str
    funding_rate: float = 0.0
    open_interest: float = 0.0
    oi_change_pct: float = 0.0
    long_short_ratio: float = 1.0
    top_trader_ls_ratio: float = 1.0
    fear_greed_index: int = 50
    fear_greed_label: str = "Neutral"
    timestamp: datetime = None
    
    def get_signal_adjustment(self) -> Dict[str, float]:
        """
        Tüm verilere göre sinyal ayarlaması hesapla
        Returns: {'buy_boost': float, 'sell_boost': float, 'warnings': list}
        """
        buy_boost = 0.0
        sell_boost = 0.0
        warnings = []
        
        # === 1. FUNDING RATE ANALİZİ ===
        # Yüksek pozitif funding = Çok long var = SHORT fırsatı
        # Negatif funding = Çok short var = LONG fırsatı
        if self.funding_rate > 0.0005:  # > %0.05
            sell_boost += 0.05
            buy_boost -= 0.05
            warnings.append(f"⚠️ Yüksek Funding: {self.funding_rate*100:.3f}% (SHORT avantajlı)")
        elif self.funding_rate < -0.0003:  # < -%0.03
            buy_boost += 0.05
            sell_boost -= 0.05
            warnings.append(f"✅ Negatif Funding: {self.funding_rate*100:.3f}% (LONG avantajlı)")
        
        # === 2. OPEN INTEREST DEĞİŞİMİ ===
        # OI artıyor + fiyat düşüyor = Short squeeze yaklaşıyor
        # OI azalıyor = Pozisyon kapatılıyor
        if self.oi_change_pct > 5:  # OI %5 arttı
            warnings.append(f"📊 OI Artışı: +{self.oi_change_pct:.1f}%")
            # Bu durumda dikkatli ol, büyük hareket gelebilir
        elif self.oi_change_pct < -5:  # OI %5 azaldı
            warnings.append(f"📉 OI Düşüşü: {self.oi_change_pct:.1f}%")
        
        # === 3. LONG/SHORT RATIO ===
        # Çoğunluk long ise = Contrarian short
        # Çoğunluk short ise = Contrarian long
        if self.long_short_ratio > 2.0:  # 2:1 long ağırlıklı
            sell_boost += 0.07
            buy_boost -= 0.03
            warnings.append(f"⚠️ Aşırı LONG: L/S={self.long_short_ratio:.2f} (Contrarian SHORT)")
        elif self.long_short_ratio < 0.5:  # 1:2 short ağırlıklı
            buy_boost += 0.07
            sell_boost -= 0.03
            warnings.append(f"✅ Aşırı SHORT: L/S={self.long_short_ratio:.2f} (Contrarian LONG)")
        
        # === 4. FEAR & GREED INDEX ===
        if self.fear_greed_index <= 20:  # Extreme Fear
            buy_boost += 0.10
            warnings.append(f"😱 EXTREME FEAR ({self.fear_greed_index}) = ALIŞ FIRSATI!")
        elif self.fear_greed_index >= 80:  # Extreme Greed
            sell_boost += 0.10
            warnings.append(f"🤑 EXTREME GREED ({self.fear_greed_index}) = SATIŞ FIRSATI!")
        elif self.fear_greed_index <= 35:  # Fear
            buy_boost += 0.05
        elif self.fear_greed_index >= 65:  # Greed
            sell_boost += 0.05
        
        return {
            'buy_boost': buy_boost,
            'sell_boost': sell_boost,
            'warnings': warnings
        }


class MarketIntelligenceProvider:
    """
    Binance ve harici API'lerden piyasa istihbaratı toplayan sınıf
    """
    
    BINANCE_FAPI_BASE = "https://fapi.binance.com"
    FEAR_GREED_API = "https://api.alternative.me/fng/"
    
    def __init__(self):
        self.cache: Dict[str, MarketIntelligence] = {}
        self.cache_ttl = 60  # 60 saniye cache
        self.last_update_time: Dict[str, float] = {}
        
        # Fear & Greed global cache (tüm marketler için aynı)
        self.fear_greed_cache: Dict[str, Any] = {}
        self.fear_greed_last_update = 0
        
        # OI geçmişi (değişim hesaplamak için)
        self.oi_history: Dict[str, List[float]] = {}
        
        logger.info("📊 Market Intelligence Provider başlatıldı")
    
    async def get_intelligence(self, symbol: str) -> MarketIntelligence:
        """
        Belirtilen sembol için tüm istihbarat verilerini topla
        """
        # Cache kontrolü
        now = time.time()
        if symbol in self.cache and symbol in self.last_update_time:
            if now - self.last_update_time[symbol] < self.cache_ttl:
                return self.cache[symbol]
        
        intel = MarketIntelligence(symbol=symbol, timestamp=datetime.now())
        
        try:
            async with aiohttp.ClientSession() as session:
                # Paralel API çağrıları
                tasks = [
                    self._fetch_funding_rate(session, symbol),
                    self._fetch_open_interest(session, symbol),
                    self._fetch_long_short_ratio(session, symbol),
                    self._fetch_fear_greed(session)
                ]
                
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Sonuçları işle
                if not isinstance(results[0], Exception) and results[0]:
                    intel.funding_rate = results[0]
                
                if not isinstance(results[1], Exception) and results[1]:
                    intel.open_interest = results[1]['oi']
                    intel.oi_change_pct = results[1]['change_pct']
                
                if not isinstance(results[2], Exception) and results[2]:
                    intel.long_short_ratio = results[2]['global']
                    intel.top_trader_ls_ratio = results[2].get('top_trader', 1.0)
                
                if not isinstance(results[3], Exception) and results[3]:
                    intel.fear_greed_index = results[3]['value']
                    intel.fear_greed_label = results[3]['label']
                
        except Exception as e:
            logger.error(f"Market intelligence fetch error: {e}")
        
        # Cache'e kaydet
        self.cache[symbol] = intel
        self.last_update_time[symbol] = now
        
        return intel
    
    async def _fetch_funding_rate(self, session: aiohttp.ClientSession, symbol: str) -> Optional[float]:
        """Funding rate'i çek"""
        try:
            url = f"{self.BINANCE_FAPI_BASE}/fapi/v1/fundingRate"
            params = {"symbol": symbol, "limit": 1}
            
            async with session.get(url, params=params, timeout=5) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data:
                        rate = float(data[0]['fundingRate'])
                        logger.debug(f"💰 {symbol} Funding Rate: {rate*100:.4f}%")
                        return rate
        except Exception as e:
            logger.debug(f"Funding rate fetch error: {e}")
        return None
    
    async def _fetch_open_interest(self, session: aiohttp.ClientSession, symbol: str) -> Optional[Dict]:
        """Open interest'i çek ve değişimi hesapla"""
        try:
            url = f"{self.BINANCE_FAPI_BASE}/fapi/v1/openInterest"
            params = {"symbol": symbol}
            
            async with session.get(url, params=params, timeout=5) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    current_oi = float(data['openInterest'])
                    
                    # OI değişimini hesapla
                    change_pct = 0.0
                    if symbol in self.oi_history and len(self.oi_history[symbol]) > 0:
                        prev_oi = self.oi_history[symbol][-1]
                        if prev_oi > 0:
                            change_pct = ((current_oi - prev_oi) / prev_oi) * 100
                    
                    # Geçmişe ekle (max 10 kayıt)
                    if symbol not in self.oi_history:
                        self.oi_history[symbol] = []
                    self.oi_history[symbol].append(current_oi)
                    if len(self.oi_history[symbol]) > 10:
                        self.oi_history[symbol].pop(0)
                    
                    logger.debug(f"📊 {symbol} OI: {current_oi:.2f} (Δ{change_pct:+.1f}%)")
                    return {'oi': current_oi, 'change_pct': change_pct}
        except Exception as e:
            logger.debug(f"Open interest fetch error: {e}")
        return None
    
    async def _fetch_long_short_ratio(self, session: aiohttp.ClientSession, symbol: str) -> Optional[Dict]:
        """Long/Short oranını çek"""
        try:
            # Global hesap oranı
            url = f"{self.BINANCE_FAPI_BASE}/futures/data/globalLongShortAccountRatio"
            params = {"symbol": symbol, "period": "5m", "limit": 1}
            
            async with session.get(url, params=params, timeout=5) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data:
                        ratio = float(data[0]['longShortRatio'])
                        logger.debug(f"⚖️ {symbol} L/S Ratio: {ratio:.2f}")
                        return {'global': ratio, 'top_trader': ratio}
        except Exception as e:
            logger.debug(f"L/S ratio fetch error: {e}")
        return None
    
    async def _fetch_fear_greed(self, session: aiohttp.ClientSession) -> Optional[Dict]:
        """Fear & Greed Index'i çek (global, günde 1 kez güncellenir)"""
        try:
            # Cache kontrolü (30 dakikada bir güncelle)
            now = time.time()
            if now - self.fear_greed_last_update < 1800 and self.fear_greed_cache:
                return self.fear_greed_cache
            
            async with session.get(self.FEAR_GREED_API, timeout=10) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data and 'data' in data and len(data['data']) > 0:
                        fg = data['data'][0]
                        result = {
                            'value': int(fg['value']),
                            'label': fg['value_classification']
                        }
                        self.fear_greed_cache = result
                        self.fear_greed_last_update = now
                        logger.info(f"😱 Fear & Greed Index: {result['value']} ({result['label']})")
                        return result
        except Exception as e:
            logger.debug(f"Fear & Greed fetch error: {e}")
        return self.fear_greed_cache if self.fear_greed_cache else None
    
    def get_cached(self, symbol: str) -> Optional[MarketIntelligence]:
        """Cache'den veri al (async olmadan)"""
        return self.cache.get(symbol)
    
    def log_intelligence(self, intel: MarketIntelligence):
        """İstihbarat verilerini logla"""
        adj = intel.get_signal_adjustment()
        
        logger.info(f"📊 MARKET INTEL {intel.symbol}:")
        logger.info(f"   ├─ Funding: {intel.funding_rate*100:+.4f}%")
        logger.info(f"   ├─ OI Change: {intel.oi_change_pct:+.1f}%")
        logger.info(f"   ├─ L/S Ratio: {intel.long_short_ratio:.2f}")
        logger.info(f"   ├─ Fear&Greed: {intel.fear_greed_index} ({intel.fear_greed_label})")
        logger.info(f"   └─ Adjustment: BUY {adj['buy_boost']:+.2f}, SELL {adj['sell_boost']:+.2f}")
        
        for warn in adj['warnings']:
            logger.info(f"   ⚠️ {warn}")


# Singleton
_market_intel_provider: Optional[MarketIntelligenceProvider] = None

def get_market_intelligence() -> MarketIntelligenceProvider:
    global _market_intel_provider
    if _market_intel_provider is None:
        _market_intel_provider = MarketIntelligenceProvider()
    return _market_intel_provider
