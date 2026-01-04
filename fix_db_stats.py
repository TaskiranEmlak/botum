import sqlite3
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_NAME = "trading_signals.db"

def fix_database_stats():
    """
    Recalculates PnL and Close Price for old records in the database.
    """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        # 1. Get all closed signals with 0 PnL or 0 Close Price
        cursor.execute('''
            SELECT id, symbol, signal_type, entry_price, tp_price, sl_price, status, close_price, closed_pnl_pct
            FROM signals 
            WHERE status != 'OPEN' 
            AND (closed_pnl_pct = 0 OR close_price = 0)
        ''')
        
        rows = cursor.fetchall()
        logging.info(f"Found {len(rows)} records to update.")
        
        updated_count = 0
        
        for row in rows:
            sig_id, symbol, signal_type, entry, tp, sl, status, close_price, pnl = row
            
            new_close_price = close_price
            new_pnl = pnl
            
            # Determine Close Price based on Status if missing
            if new_close_price == 0:
                if 'TP' in status or 'SUCCESS' in status:
                    # If it's a TP hit, assume TP price
                    # If it's Trailing, we can't know for sure, but TP is a safe conservative estimate for "Success" if no other data
                    # Or better, if we don't know, maybe we shouldn't guess? 
                    # But user wants "eskileri de hesaplasın". 
                    # Let's assume TP price for SUCCESS if close_price is missing.
                    new_close_price = tp
                elif 'SL' in status or 'FAILED' in status:
                    new_close_price = sl
                else:
                    # Unknown status, skip
                    continue
            
            # Calculate PnL if missing or if we just updated close_price
            if new_pnl == 0 and new_close_price > 0 and entry > 0:
                if signal_type == 'BUY':
                    new_pnl = (new_close_price - entry) / entry * 100
                elif signal_type == 'SELL':
                    new_pnl = (entry - new_close_price) / entry * 100
            
            # Update if changed
            if new_pnl != pnl or new_close_price != close_price:
                cursor.execute('''
                    UPDATE signals 
                    SET close_price = ?, closed_pnl_pct = ? 
                    WHERE id = ?
                ''', (new_close_price, new_pnl, sig_id))
                updated_count += 1
        
        conn.commit()
        logging.info(f"Successfully updated {updated_count} records.")
        
    except Exception as e:
        logging.error(f"Database update failed: {e}")
        conn.rollback()
    finally:
        conn.close()

if __name__ == "__main__":
    print("Starting database fix...")
    fix_database_stats()
    print("Done. Please restart your application to see the changes.")
