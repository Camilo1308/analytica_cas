# jobs.py
"""
Gestione job asincroni in-memory con thread.
Per produzione con più worker, sostituisci con Celery + Redis.
"""
import uuid
import time
import threading
import traceback
from typing import Any, Callable, Dict, Optional

# Storage globale in-memory
_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()

# Tempo di retention di un job completato (secondi)
JOB_TTL = 3600  # 1 ora


def create_job(func: Callable, *args, **kwargs) -> str:
    """
    Crea un job asincrono.
    `func` verrà eseguita in un thread separato.
    Se `func` accetta un parametro `job_id`, glielo passa automaticamente.
    Ritorna il job_id.
    """
    import inspect

    job_id = str(uuid.uuid4())
    
    with _lock:
        _jobs[job_id] = {
            'id': job_id,
            'status': 'pending',
            'created_at': time.time(),
            'started_at': None,
            'finished_at': None,
            'result': None,
            'error': None,
            'progress': 0,
            'message': 'In coda...',
        }
    
    # Controlla se `func` accetta un parametro `job_id`
    try:
        sig = inspect.signature(func)
        accepts_job_id = 'job_id' in sig.parameters
    except (ValueError, TypeError):
        accepts_job_id = False
    
    def _run():
        with _lock:
            if job_id in _jobs:
                _jobs[job_id]['status'] = 'running'
                _jobs[job_id]['started_at'] = time.time()
                _jobs[job_id]['message'] = 'Calcolo in corso...'
        
        try:
            # Passa job_id se la funzione lo accetta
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