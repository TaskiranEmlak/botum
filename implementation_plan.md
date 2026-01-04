# BOTSON 2.0: Usta Mimar Uygulama Planı

Bu plan, mevcut ticaret botunu "Usta Mimar" seviyesine yükselterek gelişmiş piyasa analizi, kurumsal ticaret konseptleri ve dinamik risk yönetimi eklemeyi hedefler.

## Hedef Tanımı
Mevcut teknik analiz botunu, "Piyasa Rejimi"ni ve "Akıllı Para" (Smart Money) izlerini anlayan sofistike, uyarlanabilir bir ticaret sistemine dönüştürmek. Hedef, düşük kaliteli sinyalleri eleyerek ve yüksek olasılıklı kurumsal kurulumlardan yararlanarak Kazanma Oranını (Win Rate) %75-85 seviyesine çıkarmaktır.

## Kullanıcı İncelemesi Gerekli
> [!IMPORTANT]
> Bu yükseltme, sinyallerin oluşturulma şeklini önemli ölçüde değiştirecektir. Sinyal sayısı azalabilir, ancak kalitelerinin artması beklenmektedir.
> **Eylem:** Kullanıcı, botun piyasa koşullarını doğru tanımladığından emin olmak için günlüklerdeki "Rejim" (Regime) durumunu izlemelidir.

## Önerilen Değişiklikler

### 1. Piyasa Rejimi Tespiti (Beyin)
Piyasa durumunu (Trend, Yatay, Volatilite) sınıflandırmak ve stratejileri dinamik olarak ayarlamak için yeni bir modül oluşturulacak.

#### [YENİ] [market_regime.py](file:///c:/Users/Windows/Desktop/botson/yeni/market_regime.py)
- **Amaç:** Mevcut piyasa rejimini belirlemek için fiyat hareketini analiz etmek.
- **Temel Özellikler:**
    - `detect_regime(df)`: 'YUKSELIS_TRENDI', 'DUSUS_TRENDI', 'YATAY_PIYASA' veya 'YUKSEK_VOLATILITE' döndürür.
    - Trend gücü için ADX kullanır.
    - Volatilite için Bollinger Bant Genişliği kullanır.
    - Trend yönü için EMA hizalamasını kullanır.

#### [DEĞİŞTİR] [strategy_engine.py](file:///c:/Users/Windows/Desktop/botson/yeni/strategy_engine.py)
- **Entegrasyon:** `market_regime` modülünü içe aktar ve sinyalleri filtrelemek için kullan.
- **Mantık:**
    - `YATAY_PIYASA` ise: RSI/Stoch dönüşlerine öncelik ver. Trend Takip sinyallerini yoksay.
    - `TREND` ise: EMA geri çekilmelerine (pullback) öncelik ver. Aşırı Alım/Satım sinyallerini yoksay (RSI boğa koşusunda yüksek kalabilir).
    - `YUKSEK_VOLATILITE` ise: Stopları sıkılaştır veya ticareti duraklat.

### 2. Akıllı Para Konseptleri (SMC) (Gözler)
Order Blocks (Emir Blokları) ve Fair Value Gaps (Adil Değer Boşlukları) gibi kurumsal izleri tespit etmek için mantık uygulanacak.

#### [YENİ] [smc_analyzer.py](file:///c:/Users/Windows/Desktop/botson/yeni/smc_analyzer.py)
- **Amaç:** Önemli kurumsal seviyeleri belirlemek.
- **Temel Özellikler:**
    - `find_order_blocks(df)`: Boğa/Ayı emir bloklarını tespit eder (güçlü hareketten önceki son mum).
    - `find_fvg(df)`: Fair Value Gaps (dengesizlikleri) tespit eder.
    - `check_liquidity_grab(df)`: "Fakeout"ları (fiyatın desteğin altına inip tekrar yukarı kapanması) tespit eder.

#### [DEĞİŞTİR] [strategy_engine.py](file:///c:/Users/Windows/Desktop/botson/yeni/strategy_engine.py)
- **Entegrasyon:** SMC seviyelerini yüksek olasılıklı giriş/çıkış noktaları olarak kullan.
- **Mantık:**
    - Giriş: Fiyat Boğa Emir Bloğuna dokunuyor + Dönüş Sinyali.
    - Filtre: Boğa FVG içine short (kısa) işlem açmaktan kaçın.

### 3. Dinamik Risk Yönetimi (Kalkan)
Sinyal kalitesine ve piyasa güvenine göre pozisyon büyüklüğünü ve riski ayarla.

#### [DEĞİŞTİR] [signal_tracker.py](file:///c:/Users/Windows/Desktop/botson/yeni/signal_tracker.py)
- **Mantık:**
    - `confidence_score` (güven puanı) bazında `position_size` (pozisyon büyüklüğü) hesapla.
    - `time_based_exit` (zaman bazlı çıkış) uygula: İşlem X dakika boyunca durgunsa kapat.

### 4. Dashboard Güncellemeleri (Yüz)
Botun yeni "Beynini" görselleştir.

#### [DEĞİŞTİR] [app.py](file:///c:/Users/Windows/Desktop/botson/yeni/app.py)
- **Arayüz:** Dashboard'a bir "Piyasa Rejimi" göstergesi ekle (örn: "Mevcut Rejim: BOĞA TRENDİ").
- **Arayüz:** Sinyal detaylarında "SMC Onayı"nı göster.

## Doğrulama Planı

### Otomatik Testler
- Bilinen trendleri ve aralıkları doğru etiketlediğini doğrulamak için `market_regime.py`yi geçmiş veriler üzerinde çalıştır.
- Order Block'ları görsel olarak doğrulamak için `smc_analyzer.py`yi çalıştır (matplotlib kullanarak).

### Manuel Doğrulama
- Botu `yeni` klasöründe başlat.
- Loglarda "Rejim Tespit Edildi: ..." mesajlarını gözlemle.
- Sinyallerin yeni mantıkla uyumlu olup olmadığını kontrol et (örn: güçlü boğa trendinde short işlem yok).
