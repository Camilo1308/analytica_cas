"""Test: verifica che i job abbiano app context."""
import threading
import time
from app import app
from models import db, User
from jobs import create_job, get_job


def worker_that_queries_db(job_id=None):
    """Simula _solve_pde_2d_wolfram_blocking: usa db dentro un thread."""
    print(f"  [worker] Thread: {threading.current_thread().name}")
    from flask import current_app
    print(f"  [worker] App context: {bool(current_app)}")
    print(f"  [worker] db id: {id(db)}")
    print(f"  [worker] current_app.extensions['sqlalchemy'] id: "
          f"{id(current_app.extensions.get('sqlalchemy'))}")
    print(f"  [worker] Match: {id(db) == id(current_app.extensions.get('sqlalchemy'))}")
    
    # Query vera
    count = User.query.count()
    print(f"  [worker] ✅ Query OK: {count} utenti")
    
    return {'success': True, 'user_count': count}


print("=" * 60)
print("TEST JOB CON APP CONTEXT")
print("=" * 60)

job_id = create_job(worker_that_queries_db, app=app)
print(f"Job creato: {job_id}")

# Poll fino a completamento
for _ in range(20):
    time.sleep(0.5)
    job = get_job(job_id)
    if job['status'] == 'done':
        print(f"\n✅ Job completato: {job['result']}")
        break
    elif job['status'] == 'error':
        print(f"\n❌ Job in errore: {job['error']}")
        break
else:
    print(f"\n⏱️ Timeout — stato finale: {job['status']}")