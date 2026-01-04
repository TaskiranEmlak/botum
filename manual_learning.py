import asyncio
import logging
import sys

# Configure logging to show process details
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ManualLearning")

try:
    from god_mode_brain import GodModeBrain
except ImportError:
    print("❌ HATA: god_mode_brain.py bulunamadı!")
    sys.exit(1)

async def main():
    print("""
    ==============================
    🧠 GOD MODE DEEP LEARNING
    ==============================
    Başlatılıyor... Groq AI ile veri analizi yapılacak.
    """)
    
    brain = GodModeBrain()
    
    try:
        print("⏳ Analiz yapılıyor, lütfen bekleyin (10-20 saniye)...")
        result = await brain.perform_deep_learning_analysis()
        
        print("\n✅ ANALİZ TAMAMLANDI!")
        print("-" * 40)
        
        if result.get('status') == 'error':
            print(f"❌ HATA: {result.get('message')}")
        else:
            print(f"📌 ÖZET: {result.get('analysis_summary', 'Özet yok')}")
            print("\n🔧 ÖNERİLEN VE UYGULANAN DEĞİŞİKLİKLER:")
            changes = result.get('suggested_changes', {})
            if changes:
                for key, val in changes.items():
                    print(f"   - {key}: {val}")
            else:
                print("   (Değişiklik önerilmedi - Mevcut ayarlar iyi)")
            
            print(f"\n💡 NEDEN: {result.get('reasoning', 'Belirtilmedi')}")

    except Exception as e:
        print(f"\n❌ Kritik Hata: {e}")
        import traceback
        traceback.print_exc()

    print("\n==============================")
    print("Botu yeniden başlatmanıza gerek yoktur (Hot Reload aktif).")
    print("Çıkış yapılıyor...")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
