# NeuroBot X: İleri Düzey Teknik Mimari ve Algoritmik Strateji Raporu (v10.5 Pro)

**Gizlilik Derecesi:** YÜKSEK
**Sistem Sürümü:** 10.5.2 (Build 2026.01.02)
**Mimari Tipi:** Hibrit Event-Driven HFT (Yüksek Frekanslı Ticaret)

---

## 1. Giriş ve Sistem Felsefesi

NeuroBot X, sıradan kural tabanlı (rule-based) botların ötesine geçerek, piyasa dinamiklerini **olasılıksal (probabilistic)** ve **bağlamsal (contextual)** olarak analiz eden, kendi kendine öğrenen (self-learning) bir otonom ticaret sistemidir.

Sistem felsefesi **"Hayatta Kalma ve Adaptasyon"** üzerine kuruludur. Bot, piyasayı yenmeye çalışmaz; piyasaya uyum sağlar. Bunu yaparken 4 farklı Yapay Zeka motorunu (Ensemble Learning) senkronize bir şekilde kullanır.

---

## 2. Detaylı Sistem Mimarisi

Sistem, Python tabanlı olup, asenkron (asyncio) bir çekirdek üzerinde çalışır. Veri akışı ve karar mekanizması, milisaniyeler mertebesinde gecikmeyle (low-latency) işlenir.

### 2.1 Veri İşleme Hattı (Data Pipeline)
Veri, ham halden işlenmiş sinyale kadar şu aşamalardan geçer:

1.  **Ingestion (Alım):** Binance WebSocket API üzerinden gerçek zamanlı fiyat (Ticker), derinlik (Depth) ve işlem (Trade) verileri alınır.
2.  **Normalization (Normalizasyon):** Farklı fiyat baremlerindeki coinler (örn. BTC vs DOGE), logaritmik getiri (log-returns) ve Z-Score normalizasyonu ile standartlaştırılır.
3.  **Feature Engineering (Özellik Mühendisliği):**
    *   Ham veri üzerine 68 farklı teknik özellik eklenir (RSI, MFI, ADX, ATR, Bollinger, vb.).
    *   **Market Regime Detection:** Piyasanın "Trend", "Yatay" veya "Volatil" olduğu tespit edilir.

### 2.2 Çok Katmanlı Karar Motoru (The Decision Matrix)

Bir işlemin açılması için **5 Farklı Onay Mekanizması**ndan geçmesi gerekir. Bu, "False Positive" (Hatalı Sinyal) oranını minimize eder.

#### Katman 1: Teknik Süzgeç (The Filter Layer)
*   **Algoritma:** Klasik TA (Teknik Analiz).
*   **Görevi:** Bariz fırsatları yakalamak.
*   **Örnek Kural:** `RSI < 30` AND `Price < LowerBB` AND `Volume > MovingAverage`.
*   **Durum:** Bu katman sadece "Aday" belirler, işlem açmaz.

#### Katman 2: FreqAI (The Probabilistic Core) - **KRİTİK MODÜL**
*   **Model:** XGBoost + LightGBM + CatBoost (Ensemble Voting Regressor).
*   **Eğitim Verisi:** Son 30 günün kayan pencere (sliding window) verisi.
*   **Girdi (Features):** 68 Teknik İndikatör + Zaman Serisi Özellikleri.
*   **Çıktı:**
    *   **Prediction:** Yön tahmini (LONG/SHORT).
    *   **Confidence Score:** Modele güven oranı (0.00 - 1.00).
    *   **Dissimilarity Index (DI):** Verinin "yabancılık" oranı.
*   **Karar Mantığı:** Eğer `DI > 0.9` (Piyasa ortamı modele çok yabancı) -> **REDDET.** (Bilinmezlik Riski).

#### Katman 3: God Mode Brain (Reinforcement Learning)
*   **Model:** Q-Learning tabanlı pekiştirmeli öğrenme.
*   **Hafıza:** SQLite tabanlı "Episodic Memory".
*   **Görevi:** Geçmiş hatalardan ders çıkarmak.
*   **Algoritma:**
    *   Her işlem sonucunda (Win/Loss) o anki "State" (Durum) veritabanına işlenir.
    *   Yeni bir sinyal geldiğinde, geçmişte benzer durumlarda ne olduğu sorgulanır.
    *   Eğer geçmişteki benzer durumlarda başarı oranı < %40 ise -> **VETO EDİLİR.**
*   **Özellik:** **Symbol Auto-Blacklist** (Sürekli kaybettiren varlıkları otomatik yasaklar).

#### Katman 4: NexusAI (Cognitive LLM Layer)
*   **Model:** Groq Llama 3 (70B) / Google Gemini 1.5 Flash.
*   **Görevi:** Sayısal veriyi "Yorumlamak".
*   **İşleyiş:** Teknik veriler (RSI: 25, Trend: Bearish, Volatilite: Yüksek) bir metin promptuna dönüştürülür ve LLM'e sorulur: *"Bu veriler bir 'Ayı Tuzağı' (Bear Trap) olabilir mi?"*
*   **Çıktı:** İnsan benzeri bir stratejik görüş ve "Sentiment Score".

#### Katman 5: Omega Scalper (Execution Layer)
*   **Görevi:** En iyi fiyattan girmek (Sniper Entry).
*   **Teknoloji:** Order Book Imbalance (Emir Defteri Dengesizliği) analizi.
*   **İşleyiş:** Alım yapmaya karar verildiğinde, tahtadaki alış/satış baskısını (Bid/Ask Pressure) izler ve mikro-saniye hassasiyetinde emri iletir.

---

## 3. "Smart Learning" (Akıllı Öğrenme) Döngüsü

Sistem statik değildir. Her 6 saatte bir aşağıdaki döngüyü çalıştırır:

1.  **Veri Toplama:** Son 6 saatin tüm piyasa verisi ve botun kendi işlem sonuçları toplanır.
2.  **Model Retraining:** FreqAI modelleri bu taze veriyle yeniden eğitilir (Incremental Learning).
3.  **Hata Analizi:** Kayıpla sonuçlanan işlemler analiz edilir ve "Zehirli Desenler" (Toxic Patterns) belirlenir.
4.  **Kural Güncelleme:** Zarar ettiren indikatör kombinasyonları için filtreler otomatik olarak sıkılaştırılır.

---

## 4. Risk Yönetim Protokolleri

Botun birincil amacı "Para Kazanmak" değil, **"Para Kaybetmemek"**tir.

*   **Dynamic Position Sizing:** Güven skoru (Confidence) ne kadar yüksekse, işlem büyüklüğü o kadar artar (Kelly Criterion benzeri).
*   **Volatility-Based SL:** Stop Loss seviyesi sabit değil, piyasa oynaklığına (ATR) göre dinamik ayarlanır.
*   **Correlaton Filter:** Aynı anda BTC, ETH ve BNB'de Long açmaz (Korelasyon Riski). Eğer market çöküyorsa, tüm pozisyonları riske atmaz.

---

## 5. Sonuç: Neden "Sessiz"?

Şu anki sistem konfigürasyonu **"Max Efficiency"** (Maksimum Verimlilik) modundadır.
*   **FreqAI DI Threshold:** 0.9 (Çok sıkı). Bilmediği sularda yüzmez.
*   **God Mode Blacklist:** Aktif. Geçmişte üzen coinlere bulaşmaz.

Bot şu an bir "Keskin Nişancı" gibi çalılıkların arasında yatmış, rüzgarın (piyasa oynaklığı) durmasını ve hedefin (kusursuz setup) tam açığa çıkmasını beklemektedir. Sık ateş etmemesi, mühimmatı (sermayeyi) koruduğu anlamına gelir.

---
*Generated by NeuroBot Technical Analysis Module*
*Date: 02.01.2026*
