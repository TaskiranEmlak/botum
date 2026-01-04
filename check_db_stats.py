import sqlite3
import pandas as pd
import os

DB_FILE = 'trading_signals.db'

def analyze_trades():
    if not os.path.exists(DB_FILE):
        print("DB Not found.")
        return

    try:
        conn = sqlite3.connect(DB_FILE)
        
        # 1. Genel İstatistikler
        df = pd.read_sql_query("SELECT * FROM trade_history", conn)
        
        if df.empty:
            print("❌ Hiç işlem geçmişi yok.")
            return

        print(f"\n📊 TOPLAM İŞLEM: {len(df)}")
        
        # PnL Analizi
        if 'pnl_percent' in df.columns:
            total_pnl = df['pnl_percent'].sum()
            avg_pnl = df['pnl_percent'].mean()
            win_rate = len(df[df['pnl_percent'] > 0]) / len(df) * 100
            print(f"💰 Toplam PnL: %{total_pnl:.2f}")
            print(f"📉 Ort. PnL: %{avg_pnl:.2f}")
            print(f"🏆 Win Rate: %{win_rate:.2f}")
            
            print("\n🔍 YÖN ANALİZİ (BUY vs SELL):")
            print(df.groupby('signal_type')['pnl_percent'].agg(['count', 'mean', 'sum']))
            
            print("\n⏱️ SON 10 İŞLEM:")
            print(df[['symbol', 'signal_type', 'pnl_percent', 'exit_reason']].tail(10))
            
    except Exception as e:
        print(f"Hata: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    analyze_trades()
