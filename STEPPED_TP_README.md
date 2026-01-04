# Stepped TP Ayarları - Manuel Düzenleme için README

Bu dosya stepped TP özelliğinin config.json üzerinden nasıl ayarlanacağını açıklar.

## config.json'da İlgili Ayarlar:

```json
"filters": {
    "STEPPED_TRAILING_ENABLED": true,    // Açık/Kapalı
    "STEPPED_TRAILING_LEVELS": "1.0, 1.2, 1.5, 1.8, 2.0",  // Kademeli seviyeler
    "TRAILING_STOP_ENABLED": false,      // Normal trailing ile çakışmasın diye kapalı
    ...
}
```

## Nasıl Çalışır:

1. SL sabit kalır (örn: -%1.0)
2. Fiyat %1.0 kar yapınca → TP %1.0 olur
3. Fiyat %1.3'e çıktı → TP %1.2 olur (son geçilen seviye)
4. Fiyat geri %1.2'ye düştü → Kapanır (SUCCESS)
5. Fiyat %2.0'a ulaştı → TP %2.0 olur

## Özelleştirme:

Seviyeleri değiştirmek için `STEPPED_TRAILING_LEVELS` değerini düzenleyin.
Örnek: `"0.8, 1.0, 1.5, 2.0, 2.5"` gibi.

Her değişiklikten sonra botu yeniden başlatın.
