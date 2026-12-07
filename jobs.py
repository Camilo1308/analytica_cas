import uuid
import time
import threading
import traceback
from typing import Any, Callable, Dict, Optional


_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
JOB_TTL = 3600


def create_job(func: Callable, *args, app=None, **kwargs) -> str:
    """
    Crea un job asincrono.
    Se `app` è fornita, il worker eseguirà dentro `app.app_context()`.
    """
    import inspect
    
    job_id = str(uuid.uuid4())
    
    with _lock:
        _jobs[job_id] = {
            'id': job_id, 'status': 'pending', 'created_at': time.time(),
            'started_at': None, 'finished_at': None,
            'result': None, 'error': None, 'progress': 0, 'message': 'In coda...',
        }
    
    try:
        sig = inspect.signature(func)
        accepts_job_id = 'job_id' in sig.parameters
    except (ValueError, TypeError):
        accepts_job_id = False
    
    def _run():
        # ✅ FIX: esegui dentro l'app context se app è fornita
        ctx = app.app_context() if app is not None else None
        try:
            if ctx is not None:
                ctx.push()
            
            with _lock:
                if job_id in _jobs:
                    _jobs[job_id]['status'] = 'running'
                    _jobs[job_id]['started_at'] = time.time()
                    _jobs[job_id]['message'] = 'Calcolo in corso...'
            
            try:
                if accepts_job_id:
                    result = func(*args, job_id=job_id, **kwargs)
                else:
                    result = func(*args, **kwargs)
                
                with _lock:
                    if job_id in _jobs:
                        _jobs[job_id]['status'] = 'done'
                        _jobs[job_id]['result'] = result
                        _jobs[job_id]['finished_at'] = time.time()
                        _jobs[job_id]['progress'] = 100
                        _jobs[job_id]['message'] = 'Completato'
            except Exception as e:
                tb = traceback.format_exc()
                print(f"[JOB {job_id}] Errore: {e}\n{tb}")
                with _lock:
                    if job_id in _jobs:
                        _jobs[job_id]['status'] = 'error'
                        _jobs[job_id]['error'] = f'{type(e).__name__}: {str(e)}'
                        _jobs[job_id]['finished_at'] = time.time()
                        _jobs[job_id]['message'] = 'Errore'
        finally:
            if ctx is not None:
                ctx.pop()     # ✅ FIX: rimuove il context (importante!)
    
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return job_id

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Ritorna lo stato del job, o None se non esiste."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        # Copia per evitare race condition durante la serializzazione
        return dict(job)


def update_job_progress(job_id: str, progress: int, message: str = None):
    """Aggiorna il progresso di un job (opzionale, per operazioni lunghe)."""
    with _lock:
        if job_id in _jobs:
            _jobs[job_id]['progress'] = progress
            if message:
                _jobs[job_id]['message'] = message


def cleanup_old_jobs():
    """Rimuove job completati più vecchi di JOB_TTL."""
    now = time.time()
    with _lock:
        to_delete = [
            jid for jid, job in _jobs.items()
            if job['finished_at'] and (now - job['finished_at']) > JOB_TTL
        ]
        for jid in to_delete:
            del _jobs[jid]


def cleanup_loop(interval: int = 300):
    """Loop di pulizia periodica (da avviare come thread daemon all'avvio)."""
    while True:
        time.sleep(interval)
        try:
            cleanup_old_jobs()
        except Exception as e:
            print(f"[JOBS] Errore cleanup: {e}")


def start_cleanup_thread():
    """Avvia il thread di pulizia. Chiamare una volta all'avvio dell'app."""
    t = threading.Thread(target=cleanup_loop, daemon=True)
    t.start()