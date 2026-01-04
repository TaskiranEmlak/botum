import sqlite3
import os

# Veritabanı dosya adı
DB_FILE = 'trading_signals.db'

def reset_db_only():
    db_path = os.path.join(os.getcwd(), DB_FILE)
    
    if not os.path.exists(db_path):
        print(f"❌ Veritabanı dosyası bulunamadı: {db_path}")
        return

    print(f"📂 Veritabanı: {db_path}")
    print("⏳ Temizlik başlıyor...")

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 1. Mevcut Tabloları Bul
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        print(f"📊 Bulunan Tablolar: {tables}")

        # 2. 'signals' Temizle (Açık Pozisyonlar)
        if 'signals' in tables:
            cursor.execute("DELETE FROM signals")
            print(f"✅ 'signals' tablosu temizlendi (Açık Pozisyonlar Sıfırlandı).")
            # Sequence sıfırla
            try: cursor.execute("DELETE FROM sqlite_sequence WHERE name='signals'")
            except: pass
        else:
            print("ℹ️ 'signals' tablosu zaten yok veya boş.")

        # 3. Geçmiş Tabloları Ara ve Temizle
        # Olası isimler: trade_history, trades, completed_trades, history
        possible_history_tables = ['trade_history', 'trades', 'completed_trades', 'history', 'closed_signals']
        cleaned_any = False
        
        for t_name in possible_history_tables:
            if t_name in tables:
                cursor.execute(f"DELETE FROM {t_name}")
                print(f"✅ '{t_name}' tablosu temizlendi (Geçmiş İşlemler).")
                cleaned_any = True
                try: cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{t_name}'")
                except: pass

        if not cleaned_any:
            print("ℹ️ Geçmiş işlemler için bilinen bir tablo bulunamadı. Sadece açık pozisyonlar temizlenmiş olabilir.")
            print("Not: Botun 'geçmiş' verisi belki sadece JSON dosyalarında tutuluyordur (ki onları koruduk).")

        conn.commit()
        conn.close()
        
        print("\n✨ İŞLEM TAMAMLANDI ✨")
        print("🧠 Beyin ve Öğrenme Verileri (AI Memory) KORUNDU.")
        print("🚀 Botu başlatabilirsiniz: python app.py")
        
    except Exception as e:
        print(f"❌ Hata oluştu: {e}")

if __name__ == "__main__":
    reset_db_only()
