import sqlite3

conn = sqlite3.connect('trading_signals.db')
cur = conn.cursor()

print("=" * 60)
print("SINYAL DURUMU ÖZETI")
print("=" * 60)
cur.execute('SELECT status, COUNT(*) as cnt FROM signals GROUP BY status')
for r in cur.fetchall():
    print(f"  {r[0]}: {r[1]}")

print("\n" + "=" * 60)
print("PNL ANALİZİ - KAPANAN SİNYALLER")
print("=" * 60)
cur.execute('''
    SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
        SUM(CASE WHEN closed_pnl_pct < 0 THEN 1 ELSE 0 END) as losses,
        SUM(CASE WHEN closed_pnl_pct = 0 THEN 1 ELSE 0 END) as breakeven,
        AVG(closed_pnl_pct) as avg_pnl,
        SUM(closed_pnl_pct) as total_pnl,
        AVG(CASE WHEN closed_pnl_pct > 0 THEN closed_pnl_pct END) as avg_win,
        AVG(CASE WHEN closed_pnl_pct < 0 THEN closed_pnl_pct END) as avg_loss
    FROM signals 
    WHERE status NOT LIKE '%OPEN%'
''')
result = cur.fetchone()
if result and result[0]:
    total, wins, losses, breakeven, avg_pnl, total_pnl, avg_win, avg_loss = result
    wins = wins or 0
    losses = losses or 0
    breakeven = breakeven or 0
    avg_pnl = avg_pnl or 0
    total_pnl = total_pnl or 0
    avg_win = avg_win or 0
    avg_loss = avg_loss or 0
    
    print(f"  Toplam Kapanan: {total}")
    print(f"  Kazanç: {wins} | Kayıp: {losses} | BE: {breakeven}")
    if total > 0:
        print(f"  Başarı Oranı: {wins/total*100:.1f}%")
    print(f"  Toplam PnL: {total_pnl:.2f}%")
    print(f"  Ortalama PnL: {avg_pnl:.2f}%")
    print(f"  Ort. Kazanç: +{avg_win:.2f}% | Ort. Kayıp: {avg_loss:.2f}%")

print("\n" + "=" * 60)
print("KAPANIŞ NEDENLERİ (status detayı)")
print("=" * 60)
cur.execute('''
    SELECT status, COUNT(*) as cnt, AVG(closed_pnl_pct) as avg_pnl, SUM(closed_pnl_pct) as total_pnl
    FROM signals 
    WHERE status NOT LIKE '%OPEN%'
    GROUP BY status
    ORDER BY cnt DESC
''')
for r in cur.fetchall():
    avg = r[2] if r[2] else 0
    total = r[3] if r[3] else 0
    print(f"  {r[0]}: {r[1]} adet (Ort: {avg:.2f}%, Toplam: {total:.2f}%)")

print("\n" + "=" * 60)
print("SON 20 KAPANAN SİNYAL")
print("=" * 60)
cur.execute('''
    SELECT symbol, signal_type, entry_price, close_price, closed_pnl_pct, status, 
           datetime(timestamp, 'localtime') as created, datetime(close_time, 'localtime') as closed
    FROM signals 
    WHERE status NOT LIKE '%OPEN%'
    ORDER BY close_time DESC 
    LIMIT 20
''')
for r in cur.fetchall():
    sym = r[0] or "?"
    dir = r[1] or "?"
    entry = r[2] or 0
    close = r[3] or 0
    pnl = r[4] or 0
    status = r[5] or "?"
    created = r[6] or "?"
    closed = r[7] or "?"
    sign = "+" if pnl >= 0 else ""
    print(f"  {sym:15} | {dir:4} | Entry: {entry:12.6f} | Close: {close:12.6f} | PnL: {sign}{pnl:.2f}% | {status}")

print("\n" + "=" * 60)
print("YÖNLERE GÖRE PERFORMANS")
print("=" * 60)
cur.execute('''
    SELECT signal_type, 
           COUNT(*) as total,
           SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
           AVG(closed_pnl_pct) as avg_pnl,
           SUM(closed_pnl_pct) as total_pnl
    FROM signals 
    WHERE status NOT LIKE '%OPEN%'
    GROUP BY signal_type
''')
for r in cur.fetchall():
    dir = r[0] or "?"
    total = r[1] or 0
    wins = r[2] or 0
    avg_pnl = r[3] or 0
    total_pnl = r[4] or 0
    winrate = (wins/total*100) if total > 0 else 0
    print(f"  {dir}: {total} işlem | WinRate: {winrate:.1f}% | Ort: {avg_pnl:.2f}% | Toplam: {total_pnl:.2f}%")

print("\n" + "=" * 60)
print("EN KÖTÜ 10 İŞLEM")
print("=" * 60)
cur.execute('''
    SELECT symbol, signal_type, closed_pnl_pct, status, datetime(close_time, 'localtime')
    FROM signals 
    WHERE status NOT LIKE '%OPEN%' AND closed_pnl_pct IS NOT NULL
    ORDER BY closed_pnl_pct ASC
    LIMIT 10
''')
for r in cur.fetchall():
    print(f"  {r[0]:15} | {r[1]:4} | PnL: {r[2]:.2f}% | {r[3]} | {r[4]}")

print("\n" + "=" * 60)
print("EN İYİ 10 İŞLEM")
print("=" * 60)
cur.execute('''
    SELECT symbol, signal_type, closed_pnl_pct, status, datetime(close_time, 'localtime')
    FROM signals 
    WHERE status NOT LIKE '%OPEN%' AND closed_pnl_pct IS NOT NULL
    ORDER BY closed_pnl_pct DESC
    LIMIT 10
''')
for r in cur.fetchall():
    print(f"  {r[0]:15} | {r[1]:4} | PnL: +{r[2]:.2f}% | {r[3]} | {r[4]}")

print("\n" + "=" * 60)
print("STRATEJİLERE GÖRE PERFORMANS")
print("=" * 60)
cur.execute('''
    SELECT strategy, 
           COUNT(*) as total,
           SUM(CASE WHEN closed_pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
           AVG(closed_pnl_pct) as avg_pnl,
           SUM(closed_pnl_pct) as total_pnl
    FROM signals 
    WHERE status NOT LIKE '%OPEN%'
    GROUP BY strategy
    ORDER BY total_pnl DESC
''')
for r in cur.fetchall():
    strat = r[0] or "?"
    total = r[1] or 0
    wins = r[2] or 0
    avg_pnl = r[3] or 0
    total_pnl = r[4] or 0
    winrate = (wins/total*100) if total > 0 else 0
    print(f"  {strat}: {total} işlem | WinRate: {winrate:.1f}% | Ort: {avg_pnl:.2f}% | Toplam: {total_pnl:.2f}%")

print("\n" + "=" * 60)
print("SL VE TP ANALİZİ")
print("=" * 60)
cur.execute('''
    SELECT 
        symbol, signal_type, entry_price, sl_price, tp_price, close_price, closed_pnl_pct, status,
        CASE 
            WHEN signal_type = 'BUY' THEN (entry_price - sl_price) / entry_price * 100
            ELSE (sl_price - entry_price) / entry_price * 100
        END as sl_distance,
        CASE 
            WHEN signal_type = 'BUY' THEN (tp_price - entry_price) / entry_price * 100
            ELSE (entry_price - tp_price) / entry_price * 100
        END as tp_distance
    FROM signals 
    WHERE status LIKE '%SL%' OR status LIKE '%FAILED%'
    ORDER BY close_time DESC
    LIMIT 15
''')
print("  SON 15 STOP LOSS KAPANAN İŞLEM:")
for r in cur.fetchall():
    sym = r[0] or "?"
    dir = r[1] or "?"
    entry = r[2] or 0
    sl = r[3] or 0
    tp = r[4] or 0
    close = r[5] or 0
    pnl = r[6] or 0
    status = r[7] or "?"
    sl_dist = r[8] or 0
    tp_dist = r[9] or 0
    print(f"  {sym:12} | {dir:4} | Entry:{entry:.6f} | SL:{sl:.6f} ({sl_dist:.2f}%) | Close:{close:.6f} | PnL:{pnl:.2f}%")

conn.close()
