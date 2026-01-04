import sqlite3
import json
import pandas as pd
from datetime import datetime
import os

DB_PATH = "trading_signals.db"
OUTPUT_FILE = "AI_PROMPT_DATA.txt"

def export_data():
    print(f"📂 Veritabanına bağlanılıyor: {DB_PATH}")
    
    if not os.path.exists(DB_PATH):
        print("❌ HATA: Veritabanı bulunamadı!")
        return

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        
        # 1. GENEL İSTATİSTİKLERİ ÇEK
        print("📊 İstatistikler toplanıyor...")
        cur.execute('''
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                SUM(closed_pnl_pct) as total_pnl,
                AVG(closed_pnl_pct) as avg_pnl
            FROM signals 
            WHERE status != 'OPEN'
        ''')
        stats = dict(cur.fetchone())
        win_rate = (stats['wins'] / stats['total'] * 100) if stats['total'] > 0 else 0
        
        # 2. DETAYLI İŞLEM GEÇMİŞİNİ ÇEK
        print("📝 İşlem geçmişi hazırlanıyor...")
        cur.execute('''
            SELECT 
                symbol, signal_type, strategy, 
                entry_price, close_price, 
                closed_pnl_pct, quality_score, confidence,
                market_regime, global_sentiment,
                features, timestamp, close_time
            FROM signals 
            WHERE status != 'OPEN'
            ORDER BY close_time DESC
            LIMIT 50
        ''')
        rows = cur.fetchall()
        
        trades_text = ""
        for row in rows:
            features = json.loads(row['features']) if row['features'] else {}
            # Sadece kritik indikatörleri al
            indicators = {
                'RSI': features.get('rsi_14'),
                'STOCH': features.get('stoch_k'),
                'ADX': features.get('adx_14'),
                'TREND': features.get('ema_trend'),
                'BTC_CORR': features.get('btc_corr_20')
            }
            
            pnl_icon = "✅" if row['closed_pnl_pct'] > 0 else "❌"
            trades_text += f"""
---
ISLEM: {row['symbol']} ({row['signal_type']}) {pnl_icon}
TARIH: {row['timestamp']} -> {row['close_time']}
SONUC: %{row['closed_pnl_pct']:.2f} PnL
REJIM: {row['market_regime']}
STRATEJI: {row['strategy']} (Conf: {row['confidence']}, Quality: {row['quality_score']})
INDIKATORLER: {json.dumps(indicators)}
"""

        # 3. CONFIG DOSYASINI OKU
        print("⚙️ Ayarlar (Config) okunuyor...")
        config_summary = "Config bulunamadı."
        if os.path.exists("config.json"):
            with open("config.json", "r", encoding="utf-8") as f:
                config = json.load(f)
                # Sadece filtreleri al, gizli keyleri alma
                config_summary = json.dumps(config.get('filters', {}), indent=2)

        # 4. PROMPT METNİNİ OLUŞTUR
        final_output = f"""
================================================================================
BU DOSYAYI KOPYALA VE YAPAY ZEKAYA (ChatGPT, Claude, Groq) YAPIŞTIR
================================================================================

SEN PROFESYONEL BİR KRİPTO ALIM-SATIM BOTU ANALİSTİSİN.
Aşağıda botumun gerçek işlem verileri ve mevcut ayarları bulunmaktadır.

GÖREVİN:
1. Neden para kaybettiğimi veya kazandığımı analiz et.
2. Hangi piyasa koşulunda (Rejim) hangi stratejinin çalışmadığını bul.
3. Mevcut 'Filtre Ayarları'mı nasıl optimize etmem gerektiğini söyle.
4. Özellikle RSI, Stoch ve Trend filtreleri için somut sayısal öneriler ver.

---
GENEL DURUM:
Toplam İşlem: {stats['total']}
Win Rate: %{win_rate:.1f}
Toplam PnL: %{stats['total_pnl']:.2f}
Ortalama İşlem Başı PnL: %{stats['avg_pnl']:.2f}
---

MEVCUT FİLTRE AYARLARI:
```json
{config_summary}
```

SON 50 İŞLEM DETAYI:
{trades_text}

================================================================================
SORULARIM:
1. Şu anki Win Rate'i arttırmak için hangi filtreyi sıkılaştırmalıyım?
2. Kaybeden işlemlerde ortak bir teknik gösterge deseni (Pattern) var mı?
3. Sence 'MIN_CONFIDENCE' ayarım yeterli mi yoksa arttırmalı mıyım?
================================================================================
"""

        # 5. DOSYAYA YAZ
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(final_output)
            
        print(f"\n✅ BAŞARILI! Dosya oluşturuldu: {OUTPUT_FILE}")
        print("👉 Bu dosyayı açın, içeriğini kopyalayın ve ChatGPT'ye sorun.")

        conn.close()

    except Exception as e:
        print(f"❌ HATA: {e}")

if __name__ == "__main__":
    export_data()
