"""
diagnose.py — Trova la fonte dell'errore "not registered with SQLAlchemy"
Esegui: python diagnose.py
"""
import os
import sys

print("=" * 70)
print("DIAGNOSI SQLALCHEMY")
print("=" * 70)

# ─── 1. Conta le istanze SQLAlchemy() nel progetto ───
print("\n[1] Istanze 'SQLAlchemy()' trovate:")
import subprocess
try:
    result = subprocess.run(
        ['grep', '-rn', 'SQLAlchemy()', '.', '--include=*.py'],
        capture_output=True, text=True, timeout=5
    )
    if result.stdout.strip():
        for line in result.stdout.strip().split('\n'):
            # Ignora virtualenv / cache
            if 'site-packages' in line or '__pycache__' in line or 'venv' in line:
                continue
            print(f"   {line}")
    else:
        print("   (nessuna istanza trovata — strano!)")
except FileNotFoundError:
    # Windows
    for root, dirs, files in os.walk('.'):
        dirs[:] = [d for d in dirs if d not in ('__pycache__', 'venv', '.venv', 'node_modules')]
        for f in files:
            if f.endswith('.py'):
                path = os.path.join(root, f)
                with open(path, encoding='utf-8', errors='ignore') as fh:
                    for i, line in enumerate(fh, 1):
                        if 'SQLAlchemy()' in line:
                            print(f"   {path}:{i}: {line.strip()}")

# ─── 2. Importa db e verifica identità ───
print("\n[2] Identità degli oggetti 'db':")
try:
    from models import db as models_db
    print(f"   models.db         = {id(models_db)} (file: {models_db.__class__.__module__})")
except Exception as e:
    print(f"   ❌ impossibile importare models.db: {e}")
    sys.exit(1)

try:
    from app import db as app_db
    print(f"   app.db            = {id(app_db)}")
    if id(models_db) == id(app_db):
        print(f"   ✅ Stessa istanza")
    else:
        print(f"   ❌ ISTANZE DIVERSE! models.db ≠ app.db")
except ImportError:
    print(f"   app.db            = (non esiste, OK)")
except Exception as e:
    print(f"   ⚠️  errore importando app.db: {e}")

# ─── 3. Verifica init_app ───
print("\n[3] Init app:")
try:
    from app import app
    print(f"   app Flask         = {id(app)}")
    
    # Cerca il nostro db tra le estensioni
    if 'sqlalchemy' in getattr(app, 'extensions', {}):
        registered = app.extensions['sqlalchemy']
        print(f"   app.extensions['sqlalchemy'] = {id(registered)}")
        if id(registered) == id(models_db):
            print(f"   ✅ db.init_app(app) è stato chiamato correttamente")
        else:
            print(f"   ❌ init_app chiamato su un db DIVERSO!")
    else:
        print(f"   ❌ app.extensions['sqlalchemy'] mancante")
        print(f"      → db.init_app(app) NON è mai stato chiamato")
        print(f"      → controlla il tuo app.py")
except Exception as e:
    print(f"   ❌ errore: {e}")

# ─── 4. Prova query banale ───
print("\n[4] Test query nel contesto app:")
try:
    from app import app
    with app.app_context():
        user_count = models_db.session.query(models_db.func.count(1)).select_from(
            __import__('models').User
        ).scalar()
        print(f"   ✅ Query OK — {user_count} utenti nel DB")
except Exception as e:
    print(f"   ❌ Query fallita: {e}")
    print(f"      Type: {type(e).__name__}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)