"""verify_db.py — Verifica rapida integrità DB"""
import os, sqlite3
from app import app

db_path = os.path.join(app.instance_path, 'cas_users.db')
print(f"📁 DB: {db_path}")
print(f"📦 Dimensione: {os.path.getsize(db_path)} bytes\n")

conn = sqlite3.connect(db_path)
cur = conn.cursor()

# Tabelle
cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
tables = [r[0] for r in cur.fetchall()]
print(f"✅ Tabelle: {tables}\n")

# Colonne di users
cur.execute("PRAGMA table_info(users)")
cols = cur.fetchall()
print("📋 Colonne 'users':")
required = ['id', 'username', 'email', 'password_hash', 'created_at',
            'total_calculations', 'theme', 'precision', 'show_steps']
present = [c[1] for c in cols]

for c in cols:
    mark = "✅" if c[1] in required else "  "
    print(f"  {mark} {c[1]:20s} {c[2]}")

missing = [c for c in required if c not in present]
if missing:
    print(f"\n⚠️  Colonne MANCANTI: {missing}")
    print("   → Devi migrare (vedi sotto)")
else:
    print(f"\n✅ Tutte le colonne richieste sono presenti")

# Conteggio righe
print()
for t in tables:
    cur.execute(f"SELECT COUNT(*) FROM {t}")
    print(f"  {t}: {cur.fetchone()[0]} righe")

# Utenti
cur.execute("SELECT id, username, email, total_calculations, theme FROM users")
users = cur.fetchall()
if users:
    print("\n👥 Utenti registrati:")
    for u in users:
        print(f"  #{u[0]} {u[1]:15s} {u[2]:25s} calcs={u[3]} theme={u[4]}")
else:
    print("\n⚠️  Nessun utente registrato")
    print("   → Vai su http://localhost:5000/register")

conn.close()