# ==========================================================
# datatemizlik.py - Tüm Öğrenme Verilerini Temizle
# ==========================================================
#
# Bu script çalıştırıldığında:
# 1. Veritabanındaki tüm sinyaller silinir
# 2. AI hafıza dosyaları sıfırlanır
# 3. Cache dosyaları silinir
# 4. Bot temiz bir sayfa ile başlar
#

import os
import sqlite3
import json
import shutil
from datetime import datetime

# Silinecek dosyalar
FILES_TO_DELETE = [
    # AI Hafıza Dosyaları
    'god_mode_memory.json',
    'ultra_brain_memory.json',
    'omega_scalper_memory.json',
    'learning_memory.json',
    
    # Cache Dosyaları
    'training_data_cache.pkl',
    'feature_cache.pkl',
    
    # Log Dosyaları (opsiyonel)
    # 'uas_v8_analyst.log',
]

# Veritabanı dosyası
DATABASE_FILE = 'trading_signals.db'

def print_header():
    print("=" * 60)
    print("🗑️  DATA TEMİZLİK ARACI")
    print("=" * 60)
    print(f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 60)

def backup_database():
    """Veritabanını yedekle"""
    if os.path.exists(DATABASE_FILE):
        backup_name = f"trading_signals_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
        shutil.copy(DATABASE_FILE, backup_name)
        print(f"✅ Veritabanı yedeklendi: {backup_name}")
        return backup_name
    return None

def clear_database():
    """Veritabanındaki tüm sinyalleri sil"""
    if not os.path.exists(DATABASE_FILE):
        print("⚠️  Veritabanı bulunamadı, atlanıyor...")
        return
    
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        cur = conn.cursor()
        
        # Sinyal sayısını al
        cur.execute("SELECT COUNT(*) FROM signals")
        count = cur.fetchone()[0]
        
        # Tüm sinyalleri sil
        cur.execute("DELETE FROM signals")
        conn.commit()
        
        print(f"✅ Veritabanı temizlendi: {count} sinyal silindi")
        conn.close()
    except Exception as e:
        print(f"❌ Veritabanı hatası: {e}")

def delete_memory_files():
    """AI hafıza dosyalarını sil"""
    deleted = 0
    for file in FILES_TO_DELETE:
        if os.path.exists(file):
            try:
                os.remove(file)
                print(f"✅ Silindi: {file}")
                deleted += 1
            except Exception as e:
                print(f"❌ Silinemedi {file}: {e}")
        else:
            print(f"⏭️  Atlandı (bulunamadı): {file}")
    
    return deleted

def reset_config_learning():
    """Config'deki öğrenme istatistiklerini sıfırla (opsiyonel)"""
    config_file = 'config.json'
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Öğrenme istatistiklerini sıfırla (varsa)
            if 'learning_stats' in config:
                config['learning_stats'] = {}
                
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            
            print("✅ Config öğrenme istatistikleri sıfırlandı")
        except Exception as e:
            print(f"⚠️  Config güncellenemedi: {e}")

def main():
    print_header()
    
    # Onay al
    print("\n⚠️  DİKKAT: Bu işlem geri alınamaz!")
    print("Aşağıdaki veriler silinecek:")
    print("  - Tüm sinyal geçmişi (veritabanı)")
    print("  - AI öğrenme hafızaları (God Mode, Ultra Brain, OMEGA)")
    print("  - Cache dosyaları")
    print()
    
    confirm = input("Devam etmek istiyor musunuz? (evet/hayır): ").strip().lower()
    
    if confirm not in ['evet', 'e', 'yes', 'y']:
        print("\n❌ İşlem iptal edildi.")
        return
    
    print("\n" + "-" * 60)
    print("🔄 Temizlik başlıyor...\n")
    
    # 1. Veritabanını yedekle
    print("[1/4] Veritabanı yedekleniyor...")
    backup_database()
    
    # 2. Veritabanını temizle
    print("\n[2/4] Veritabanı temizleniyor...")
    clear_database()
    
    # 3. Hafıza dosyalarını sil
    print("\n[3/4] AI hafıza dosyaları siliniyor...")
    deleted = delete_memory_files()
    
    # 4. Config'i güncelle
    print("\n[4/4] Config güncelleniyor...")
    reset_config_learning()
    
    print("\n" + "=" * 60)
    print("✅ TEMİZLİK TAMAMLANDI!")
    print("=" * 60)
    print("\nBot artık temiz bir sayfa ile başlayabilir.")
    print("Yeni öğrenme verileri sıfırdan oluşturulacak.")
    print("\n🚀 Botu başlatmak için: python app.py")

if __name__ == "__main__":
    main()