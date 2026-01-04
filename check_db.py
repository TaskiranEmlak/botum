import sqlite3
import json

db_path = "trading_signals.db"

try:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Total signals
    cursor.execute("SELECT COUNT(*) FROM signals")
    total = cursor.fetchone()[0]
    print(f"Toplam Sinyal Sayısı: {total}")
    
    # Open signals
    cursor.execute("SELECT COUNT(*) FROM signals WHERE status = 'OPEN'")
    open_count = cursor.fetchone()[0]
    print(f"Açık Sinyal Sayısı: {open_count}")
    
    # Closed signals
    cursor.execute("SELECT COUNT(*) FROM signals WHERE status != 'OPEN'")
    closed_count = cursor.fetchone()[0]
    print(f"Kapalı Sinyal Sayısı: {closed_count}")
    
    # Last 5 signals
    print("\n=== Son 5 Sinyal ===")
    cursor.execute("SELECT id, symbol, signal_type, status, current_pnl_pct, closed_pnl_pct FROM signals ORDER BY id DESC LIMIT 5")
    for row in cursor.fetchall():
        print(f"ID: {row[0]} | {row[1]} | {row[2]} | Status: {row[3]} | PnL: {row[4] or row[5]}")
    
    conn.close()
except Exception as e:
    print(f"Hata: {e}")
