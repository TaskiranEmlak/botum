# -*- coding: utf-8 -*-
"""
NEXUS AI v2.0 - SENKRON VERSİYON
================================
Event loop sorunu yaşamadan çalışır.
Groq (Ana) + Gemini (Yedek) + Offline (Son Çare)
"""

import requests
import json
import logging
import time
from datetime import datetime
from typing import Dict, Optional, Any, Tuple
import hashlib

logger = logging.getLogger("nexus_ai")

# Varsayılan config
DEFAULT_CONFIG = {
    "enabled": True,
    "groq_api_key": "",
    "gemini_api_key": "",
    "confidence_weight": 0.3,
    "max_daily_calls": 10000,
    "min_call_interval": 2.5,
    "cache_ttl": 300,
    "use_for_signals": True,
    "use_for_optimization": True,
    "timeout_seconds": 10
}


class NexusAI:
    """
    Trading Bot için merkezi AI karar destek sistemi.
    SENKRON versiyon - Event loop sorunu yok.
    """
    
    def __init__(self, config: Dict = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        
        self.groq_api_key = self.config.get('groq_api_key', '')
        self.gemini_api_key = self.config.get('gemini_api_key', '')
        
        # Rate limiting
        self.last_call_time = 0.0
        self.min_call_interval = self.config.get('min_call_interval', 2.5)
        self.daily_calls = 0
        self.max_daily_calls = self.config.get('max_daily_calls', 10000)
        self.daily_reset_time = datetime.now()
        
        # AKILLI RATE LIMIT - Groq disable tracking
        self.groq_disabled_until = 0.0  # Unix timestamp when Groq disabled
        self.groq_backoff_minutes = 5   # Rate limit sonrası kaç dakika bekle
        self.consecutive_rate_limits = 0  # Ardışık rate limit sayısı
        
        # Cache
        self.response_cache: Dict[str, Tuple[str, datetime]] = {}
        self.cache_ttl = self.config.get('cache_ttl', 300)
        self.max_cache_size = 200
        
        # İstatistikler
        self.stats = {
            'total_calls': 0,
            'groq_calls': 0,
            'gemini_calls': 0,
            'offline_calls': 0,
            'cache_hits': 0,
            'errors': 0,
            'rate_limits': 0
        }
        
        self.timeout = self.config.get('timeout_seconds', 10)
        
        if self.groq_api_key:
            logger.info("🧠 NEXUS AI v2.1 Başlatıldı - Akıllı Rate Limit Koruması aktif")
        else:
            logger.warning("⚠️ NEXUS AI: Groq API key yok, offline modda çalışacak")
            
    def update_config(self, new_config: Dict):
        """Hot-reload için config güncelle"""
        self.config.update(new_config)
        self.groq_api_key = self.config.get('groq_api_key', self.groq_api_key)
        self.gemini_api_key = self.config.get('gemini_api_key', self.gemini_api_key)
        logger.info(f"🔄 NEXUS AI Config Güncellendi. Groq: {'✅' if self.groq_api_key else '❌'}, Gemini: {'✅' if self.gemini_api_key else '❌'}")
    
    def _reset_daily_counter(self):
        """Günlük sayacı sıfırla"""
        now = datetime.now()
        if now.date() > self.daily_reset_time.date():
            self.daily_calls = 0
            self.daily_reset_time = now
            logger.info("🔄 NEXUS AI: Günlük API limiti sıfırlandı")
    
    def _get_cache_key(self, prompt: str) -> str:
        return hashlib.md5(prompt[:200].encode()).hexdigest()
    
    def _check_cache(self, prompt: str) -> Optional[str]:
        cache_key = self._get_cache_key(prompt)
        if cache_key in self.response_cache:
            cached_response, cached_time = self.response_cache[cache_key]
            if (datetime.now() - cached_time).seconds < self.cache_ttl:
                self.stats['cache_hits'] += 1
                return cached_response
            else:
                del self.response_cache[cache_key]
        return None
    
    def _add_to_cache(self, prompt: str, response: str):
        if len(self.response_cache) >= self.max_cache_size:
            items = sorted(self.response_cache.items(), key=lambda x: x[1][1])
            for key, _ in items[:int(self.max_cache_size * 0.2)]:
                del self.response_cache[key]
        
        cache_key = self._get_cache_key(prompt)
        self.response_cache[cache_key] = (response, datetime.now())
    
    def _rate_limit_wait(self):
        """Rate limit beklemesi"""
        self._reset_daily_counter()
        
        now = time.time()
        elapsed = now - self.last_call_time
        
        if elapsed < self.min_call_interval:
            wait_time = self.min_call_interval - elapsed
            time.sleep(wait_time)
        
        self.last_call_time = time.time()
    
    # ============================================================
    # SENKRON API FONKSİYONLARI
    # ============================================================
    
    def analyze_signal_sync(self, features: Dict, symbol: str, 
                           signal_type: str = None, ml_confidence: float = 0.5) -> Dict[str, Any]:
        """
        Sinyal analizi - SENKRON versiyon.
        """
        if not self.config.get('use_for_signals', True):
            return self._default_signal_response()
        
        prompt = f"""ROLE: You are an Elite Algorithmic Trader & Risk Manager.
PRIORITY: CAPITAL PRESERVATION. "It is better to miss a trade than to lose money."
STRATEGY: Trend Following & Mean Reversion (only in Sideways). NEVER trade against a Strong Trend.

CONTEXT:
SYMBOL: {symbol}
PROPOSED SIGNAL: {signal_type or 'UNCERTAIN'} (ML Conf: {ml_confidence:.2f})

TECHNICAL METRICS:
- RSI(14): {features.get('rsi_14', 50):.1f} (Overbought >80, Oversold <20)
- ADX(14): {features.get('adx_14', 25):.1f} (Trend Strength)
- Trend DI: +DI={features.get('plus_di', 0):.1f}, -DI={features.get('minus_di', 0):.1f}
- Stoch K/D: {features.get('stoch_k', 50):.1f}/{features.get('stoch_d', 50):.1f}
- ATR%: {features.get('atr_pct', 1):.2f}% (Volatility Risk)
- Volume Ratio: {features.get('volume_ratio', 1):.2f}x
- BB Width: {features.get('bb_width', 2):.2f}%

DECISION RULES:
1. REJECT if ADX > 30 and Trend opposes Signal (Strong Trend Veto).
2. REJECT if Volatility (ATR%) is extreme (>3%).
3. REQUIRE Confluence (RSI + Momentum + Volume).
4. SKEPTICISM: Assume the signal is false until proven otherwise.

OUTPUT JSON ONLY:
{{"approved": true/false, "recommendation": "BUY/SELL/HOLD", "confidence_adj": -0.15 to 0.15, "reasoning": "Strict & concise reason", "risk": "LOW/MEDIUM/HIGH"}}"""

        try:
            response = self._call_ai_sync(prompt)
            return self._parse_signal_response(response, signal_type)
        except Exception as e:
            logger.error(f"NEXUS AI sinyal analiz hatası: {e}")
            self.stats['errors'] += 1
            return self._default_signal_response()
    
    def analyze_exit_sync(self, position: Dict, current_price: float) -> Dict[str, Any]:
        """
        Çıkış analizi - SENKRON versiyon.
        """
        symbol = position.get('symbol', 'UNKNOWN')
        signal_type = position.get('signal_type', 'BUY')
        entry_price = position.get('entry_price', current_price)
        tp_price = position.get('tp_price', entry_price * 1.02)
        sl_price = position.get('sl_price', entry_price * 0.98)
        current_pnl = position.get('current_pnl_pct', 0)
        duration_mins = position.get('duration_mins', 0)
        
        if signal_type == 'BUY':
            tp_distance = ((tp_price - current_price) / current_price) * 100
            sl_distance = ((current_price - sl_price) / current_price) * 100
        else:
            tp_distance = ((current_price - tp_price) / current_price) * 100
            sl_distance = ((sl_price - current_price) / current_price) * 100
        
        prompt = f"""Açık kripto pozisyonu analizi. Şimdi çıkmalı mıyım?

SEMBOL: {symbol}
YÖN: {signal_type}
PnL: {current_pnl:+.2f}%
TP UZAKLIK: {tp_distance:+.2f}%
SL UZAKLIK: {sl_distance:+.2f}%
SÜRE: {duration_mins:.0f} dakika

KARARINI VER:
- Kar %0.5+ VE geri dönüş riski yüksekse: ÇIKIŞ
- Zarar %0.5+ VE toparlanma düşükse: ZARAR KES
- Aksi halde BEKLE

JSON cevap: {{"exit": true/false, "reason": "max 15 kelime"}}"""

        try:
            response = self._call_ai_sync(prompt)
            return self._parse_exit_response(response)
        except Exception as e:
            logger.debug(f"NEXUS AI çıkış analiz hatası: {e}")
            return {'exit': False, 'reason': 'AI error'}
    
    def _call_ai_sync(self, prompt: str) -> str:
        """
        SENKRON AI çağrısı - Groq -> Gemini -> Offline
        """
        self._reset_daily_counter()
        if self.daily_calls >= self.max_daily_calls:
            logger.warning(f"⚠️ NEXUS AI: Günlük limit aşıldı ({self.daily_calls}/{self.max_daily_calls})")
            self.stats['rate_limits'] += 1
            return self._offline_analysis(prompt)
        
        # Cache kontrolü
        cached = self._check_cache(prompt)
        if cached:
            return cached
        
        # Rate limit beklemesi
        self._rate_limit_wait()
        
        self.stats['total_calls'] += 1
        
        # 1. Groq dene (AKILLI RATE LIMIT KONTROLÜ)
        if self.groq_api_key:
            # Groq disabled mı kontrol et
            now = time.time()
            if now < self.groq_disabled_until:
                remaining = int((self.groq_disabled_until - now) / 60)
                # Sadece 1 kez log bas (her 30 saniyede bir)
                if int(now) % 30 == 0:
                    logger.debug(f"⏳ Groq kalan bekleme: {remaining} dakika")
            else:
                # Groq aktif, dene
                try:
                    response = self._call_groq_sync(prompt)
                    if response:
                        self._add_to_cache(prompt, response)
                        self.stats['groq_calls'] += 1
                        self.daily_calls += 1
                        self.consecutive_rate_limits = 0  # Başarılı, sayacı sıfırla
                        return response
                except Exception as e:
                    logger.warning(f"Groq API hatası: {e}")
        
        # 2. Gemini dene
        if self.gemini_api_key:
            try:
                response = self._call_gemini_sync(prompt)
                if response:
                    self._add_to_cache(prompt, response)
                    self.stats['gemini_calls'] += 1
                    self.daily_calls += 1
                    return response
            except Exception as e:
                logger.warning(f"Gemini API hatası: {e}")
        
        # 3. Offline fallback
        self.stats['offline_calls'] += 1
        return self._offline_analysis(prompt)
    
    def _call_groq_sync(self, prompt: str) -> Optional[str]:
        """Groq API - SENKRON"""
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.groq_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a strict, risk-averse Quantitative Trader. Return ONLY valid JSON."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 300,
                    "top_p": 0.9
                },
                timeout=self.timeout
            )
            
            if resp.status_code == 200:
                data = resp.json()
                content = data['choices'][0]['message']['content']
                logger.debug(f"🧠 Groq yanıt: {content[:80]}...")
                return content
            elif resp.status_code == 429:
                self.stats['rate_limits'] += 1
                self.consecutive_rate_limits += 1
                
                # Exponential backoff: Her ardışık rate limit'te bekleme süresini artır
                backoff_minutes = min(self.groq_backoff_minutes * self.consecutive_rate_limits, 30)
                self.groq_disabled_until = time.time() + (backoff_minutes * 60)
                
                logger.warning(f"⚠️ Groq rate limit! {backoff_minutes} dakika devre dışı. Gemini'ye geçiliyor...")
                
                # Gemini dene (Groq'tan dönen recursive çağrıyı kaldırdık)
                return None  # Caller Gemini'yi deneyecek
            else:
                logger.error(f"Groq API hatası {resp.status_code}: {resp.text[:100]}")
                return None
        except requests.exceptions.Timeout:
            logger.warning("Groq API timeout")
            return None
        except Exception as e:
            logger.error(f"Groq bağlantı hatası: {e}")
            return None
    
    def _call_gemini_sync(self, prompt: str) -> Optional[str]:
        """Gemini API - SENKRON"""
        if not self.gemini_api_key:
            return None
        
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={self.gemini_api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.3,
                        "maxOutputTokens": 300
                    }
                },
                timeout=self.timeout
            )
            
            if resp.status_code == 200:
                data = resp.json()
                content = data['candidates'][0]['content']['parts'][0]['text']
                logger.debug(f"🧠 Gemini yanıt: {content[:80]}...")
                return content
            elif resp.status_code == 429:
                self.stats['rate_limits'] += 1
                logger.warning("⚠️ Gemini rate limit aşıldı!")
                return None
            else:
                return None
        except Exception as e:
            logger.error(f"Gemini hatası: {e}")
            return None
    
    def _offline_analysis(self, prompt: str) -> str:
        """
        Offline analiz (son çare)
        ⚠️ CRITICAL FIX: Artık approved: TRUE dönüyor!
        Neden: API çalışmazken sinyalleri engellemek yerine, diğer beyinlerin kararına güvenmeliyiz.
        """
        logger.warning("🔌 NEXUS AI: Offline mod aktif - Diğer beyinlerin kararına güveniliyor")
        
        if "sinyal" in prompt.lower() or "approved" in prompt.lower():
            # ⚠️ BEFORE: approved: false -> tüm ~%70 güvenli sinyalleri REDDETTİK
            # ⚠️ AFTER: approved: true -> sinyali geçir, diğer beyinler filtreledi zaten
            return '{"approved": true, "recommendation": "HOLD", "confidence_adj": 0, "reasoning": "API offline - diğer beyinlere güveniliyor", "risk": "MEDIUM"}'
        elif "optimizasyon" in prompt.lower() or "changes" in prompt.lower():
            return '{"changes": [], "assessment": "API offline"}'
        elif "exit" in prompt.lower() or "çıkış" in prompt.lower():
            return '{"exit": false, "reason": "API offline"}'
        else:
            return '{"sentiment": "NEUTRAL", "strength": 0.5, "advice": "API offline"}'
    
    # ============================================================
    # ASYNC WRAPPERS (uyumluluk için)
    # ============================================================
    
    async def analyze_signal(self, features: Dict, symbol: str, 
                            signal_type: str = None, ml_confidence: float = 0.5) -> Dict[str, Any]:
        """Async wrapper - aslında sync çalışır"""
        return self.analyze_signal_sync(features, symbol, signal_type, ml_confidence)
    
    async def analyze_exit(self, position: Dict, current_price: float) -> Dict[str, Any]:
        """Async wrapper - aslında sync çalışır"""
        return self.analyze_exit_sync(position, current_price)
    
    async def _call_ai(self, prompt: str) -> str:
        """Async wrapper"""
        return self._call_ai_sync(prompt)
    
    # ============================================================
    # PARSE FONKSİYONLARI
    # ============================================================
    
    def _parse_signal_response(self, response: str, expected_signal: str = None) -> Dict[str, Any]:
        default = self._default_signal_response()
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start == -1 or end == 0:
                return default
            
            data = json.loads(response[start:end])
            
            return {
                'approved': data.get('approved', False),
                'recommendation': data.get('recommendation', 'HOLD'),
                'confidence_adjustment': max(-0.15, min(0.15, float(data.get('confidence_adj', 0)))),
                'reasoning': str(data.get('reasoning', 'AI analizi'))[:100],
                'risk_level': data.get('risk', 'MEDIUM')
            }
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Sinyal parse hatası: {e}")
            return default
    
    def _parse_exit_response(self, response: str) -> Dict[str, Any]:
        default = {'exit': False, 'reason': 'Parse error'}
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start == -1 or end == 0:
                return default
            
            data = json.loads(response[start:end])
            return {
                'exit': bool(data.get('exit', False)),
                'reason': str(data.get('reason', ''))[:50]
            }
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.debug(f"Çıkış parse hatası: {e}")
            return default
    
    def _default_signal_response(self) -> Dict[str, Any]:
        return {
            'approved': True,
            'recommendation': 'HOLD',
            'confidence_adjustment': 0,
            'reasoning': 'AI analizi yapılamadı',
            'risk_level': 'MEDIUM'
        }
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            **self.stats,
            'daily_calls': self.daily_calls,
            'max_daily_calls': self.max_daily_calls,
            'cache_size': len(self.response_cache),
            'groq_available': bool(self.groq_api_key),
            'gemini_available': bool(self.gemini_api_key)
        }
    
    async def close(self):
        """Uyumluluk için boş"""
        pass


# ============================================================
# SINGLETON
# ============================================================

_nexus_instance: Optional[NexusAI] = None

def get_nexus_ai(config: Dict = None) -> NexusAI:
    global _nexus_instance
    if _nexus_instance is None:
        _nexus_instance = NexusAI(config or {})
    return _nexus_instance

def reset_nexus_ai():
    global _nexus_instance
    _nexus_instance = None


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":
    config = {
        'groq_api_key': 'apikey'
    }
    
    ai = NexusAI(config)
    
    features = {
        'rsi_14': 35,
        'stoch_k': 25,
        'stoch_d': 30,
        'macd_hist': 0.001,
        'adx_14': 28,
        'atr_pct': 1.2,
        'ema_12_dist': -0.5,
        'volume_ratio': 1.8,
        'bb_width': 2.5
    }
    
    result = ai.analyze_signal_sync(features, "BTCUSDT", "BUY", 0.65)
    print(f"Sinyal Analizi: {result}")
    print(f"\nİstatistikler: {ai.get_stats()}")
