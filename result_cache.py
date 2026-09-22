"""
ResultCache — Cache in-memory (thread-safe) per i risultati dei solver.

Caratteristiche:
    - TTL (time-to-live) configurabile
    - Limite di dimensione (LRU-like eviction)
    - Chiave basata su hash SHA-256 degli input normalizzati
    - Statistiche hits/misses/evictions
    - Persistenza opzionale su file JSON

Uso:
    from result_cache import cache

    # Genera chiave
    key = cache.make_key(equations_str, variables, options)

    # Prova a leggere
    cached = cache.get(key)
    if cached is not None:
        return cached

    # Calcola e salva
    result = solve(...)
    cache.set(key, result)
    return result
"""

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional


# =============================================================================
# CACHE
# =============================================================================

class ResultCache:
    """Cache thread-safe con TTL e LRU eviction."""

    DEFAULT_TTL = 3600        # 1 ora
    DEFAULT_MAX_SIZE = 500    # massimo 500 voci
    DEFAULT_PERSIST = False   # non salvare su disco di default
    DEFAULT_PERSIST_PATH = '.cache_results.json'

    def __init__(self, ttl: int = None, max_size: int = None,
                 persist: bool = None, persist_path: str = None):
        self.ttl = ttl if ttl is not None else self.DEFAULT_TTL
        self.max_size = max_size if max_size is not None else self.DEFAULT_MAX_SIZE
        self.persist = persist if persist is not None else self.DEFAULT_PERSIST
        self.persist_path = persist_path or self.DEFAULT_PERSIST_PATH

        # Storage: {key: {'value': ..., 'expires_at': ...}}
        self._store: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

        # Statistiche
        self._stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'sets': 0,
        }

        # Carica da disco se richiesto
        if self.persist:
            self._load_from_disk()

    # -------------------------------------------------------------------------
    # CHIAVE
    # -------------------------------------------------------------------------

    @staticmethod
    def make_key(equations: List[str], variables: List[str],
                 options: Optional[Dict[str, Any]] = None) -> str:
        """
        Genera una chiave SHA-256 deterministica dai parametri.

        Normalizza:
            - ordine delle equazioni (sort)
            - ordine delle variabili (sort)
            - spazi bianchi
            - options: solo le chiavi rilevanti
        """
        # Normalizza le equazioni: rimuovi spazi, ordina
        eqs_norm = sorted(
            " ".join(eq.split()) for eq in equations if eq.strip()
        )
        vars_norm = sorted(v.strip() for v in variables if v.strip())

        # Options: solo quelle che influenzano il risultato
        relevant_options = {}
        if options:
            for k in ('allow_complex', 'use_wolfram', 'verify'):
                if k in options:
                    relevant_options[k] = options[k]

        payload = {
            'equations': eqs_norm,
            'variables': vars_norm,
            'options': relevant_options,
        }

        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode('utf-8')).hexdigest()

    # -------------------------------------------------------------------------
    # GET / SET
    # -------------------------------------------------------------------------

    def get(self, key: str) -> Optional[Any]:
        """
        Ritorna il valore associato alla chiave, o None se non esiste
        o è scaduto.
        """
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._stats['misses'] += 1
                return None

            # Controlla scadenza
            if entry['expires_at'] < time.time():
                del self._store[key]
                self._stats['misses'] += 1
                return None

            # Aggiorna LRU
            self._store.move_to_end(key)
            self._stats['hits'] += 1
            return entry['value']

    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """
        Salva un valore nella cache.
        Se la cache è piena, rimuove la voce più vecchia (LRU).
        """
        with self._lock:
            expires_at = time.time() + (ttl if ttl is not None else self.ttl)
            self._store[key] = {
                'value': value,
                'expires_at': expires_at,
                'created_at': time.time(),
            }
            self._store.move_to_end(key)
            self._stats['sets'] += 1

            # Eviction se supera il limite
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self._stats['evictions'] += 1

        # Persistenza
        if self.persist:
            self._save_to_disk()

    # -------------------------------------------------------------------------
    # INVALIDAZIONE
    # -------------------------------------------------------------------------

    def invalidate(self, key: str) -> bool:
        """Rimuove una voce specifica. Ritorna True se esisteva."""
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self):
        """Svuota completamente la cache."""
        with self._lock:
            self._store.clear()
            self._stats = {
                'hits': 0, 'misses': 0, 'evictions': 0, 'sets': 0,
            }
        if self.persist:
            self._save_to_disk()

    def cleanup(self):
        """Rimuove tutte le voci scadute."""
        now = time.time()
        with self._lock:
            expired_keys = [
                k for k, v in self._store.items()
                if v['expires_at'] < now
            ]
            for k in expired_keys:
                del self._store[k]
        return len(expired_keys)

    # -------------------------------------------------------------------------
    # STATISTICHE
    # -------------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Ritorna statistiche di utilizzo."""
        with self._lock:
            total = self._stats['hits'] + self._stats['misses']
            hit_rate = (
                self._stats['hits'] / total if total > 0 else 0.0
            )
            return {
                **self._stats,
                'size': len(self._store),
                'max_size': self.max_size,
                'ttl': self.ttl,
                'hit_rate': hit_rate,
            }

    def print_stats(self):
        """Stampa le statistiche in modo leggibile."""
        s = self.stats()
        print("=" * 50)
        print("RESULT CACHE STATS")
        print("=" * 50)
        print(f"  Size:      {s['size']} / {s['max_size']}")
        print(f"  Hits:      {s['hits']}")
        print(f"  Misses:    {s['misses']}")
        print(f"  Sets:      {s['sets']}")
        print(f"  Evictions: {s['evictions']}")
        print(f"  Hit rate:  {s['hit_rate']*100:.1f}%")
        print(f"  TTL:       {s['ttl']}s")
        print("=" * 50)

    # -------------------------------------------------------------------------
    # PERSISTENZA SU DISCO
    # -------------------------------------------------------------------------

    def _save_to_disk(self):
        """Salva la cache su file JSON."""
        try:
            with self._lock:
                data = {
                    'version': 1,
                    'saved_at': time.time(),
                    'entries': [
                        {
                            'key': k,
                            'value': self._json_safe(v['value']),
                            'expires_at': v['expires_at'],
                            'created_at': v['created_at'],
                        }
                        for k, v in self._store.items()
                    ],
                }
            with open(self.persist_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[cache] Errore salvataggio su disco: {e}")

    def _load_from_disk(self):
        """Carica la cache da file JSON."""
        if not os.path.exists(self.persist_path):
            return
        try:
            with open(self.persist_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            now = time.time()
            with self._lock:
                for entry in data.get('entries', []):
                    if entry['expires_at'] < now:
                        continue
                    self._store[entry['key']] = {
                        'value': entry['value'],
                        'expires_at': entry['expires_at'],
                        'created_at': entry.get('created_at', now),
                    }
            print(f"[cache] Caricate {len(self._store)} voci da {self.persist_path}")
        except Exception as e:
            print(f"[cache] Errore caricamento da disco: {e}")

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """
        Converte un valore in qualcosa di serializzabile in JSON.
        Rimuove oggetti SymPy non serializzabili, sostituendoli con None.
        """
        # Caso base: tipi serializzabili direttamente
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, (list, tuple)):
            return [ResultCache._json_safe(v) for v in value]
        if isinstance(value, dict):
            return {
                str(k): ResultCache._json_safe(v)
                for k, v in value.items()
            }
        # Oggetti SymPy o altri → non serializzabili
        return None


# =============================================================================
# ISTANZA GLOBALE
# =============================================================================

# Cache condivisa da tutto il progetto
# Modificabile con environment: CACHE_TTL, CACHE_MAX_SIZE, CACHE_PERSIST
import os as _os

cache = ResultCache(
    ttl=int(_os.environ.get('CACHE_TTL', '3600')),
    max_size=int(_os.environ.get('CACHE_MAX_SIZE', '500')),
    persist=_os.environ.get('CACHE_PERSIST', 'false').lower() == 'true',
    persist_path=_os.environ.get('CACHE_PERSIST_PATH', '.cache_results.json'),
)