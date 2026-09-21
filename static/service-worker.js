// =============================================================================
// SERVICE WORKER - Analytica CAS
// Gestisce la cache offline e l'installazione PWA
// =============================================================================

const CACHE_NAME = 'analytica-cas-v1';
const RUNTIME_CACHE = 'analytica-cas-runtime-v1';

// File essenziali da cachare al primo avvio
const PRECACHE_URLS = [
    '/',
    '/static/manifest.json',
    'https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css',
    'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css',
    'https://cdn.plot.ly/plotly-2.24.1.min.js',
    'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css',
    'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js',
    'https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js'
];

// =============================================================================
// INSTALLAZIONE
// =============================================================================
self.addEventListener('install', function(event) {
    console.log('[SW] Installazione...');
    event.waitUntil(
        caches.open(CACHE_NAME)
            .then(function(cache) {
                console.log('[SW] Caching file essenziali');
                return cache.addAll(PRECACHE_URLS);
            })
            .then(function() {
                return self.skipWaiting();
            })
            .catch(function(err) {
                console.error('[SW] Errore installazione:', err);
            })
    );
});

// =============================================================================
// ATTIVAZIONE
// =============================================================================
self.addEventListener('activate', function(event) {
    console.log('[SW] Attivazione...');
    event.waitUntil(
        caches.keys().then(function(cacheNames) {
            return Promise.all(
                cacheNames.map(function(cacheName) {
                    if (cacheName !== CACHE_NAME && cacheName !== RUNTIME_CACHE) {
                        console.log('[SW] Rimuovo cache vecchia:', cacheName);
                        return caches.delete(cacheName);
                    }
                })
            );
        }).then(function() {
            return self.clients.claim();
        })
    );
});

// =============================================================================
// FETCH
// =============================================================================
self.addEventListener('fetch', function(event) {
    const request = event.request;
    const url = new URL(request.url);
    
    // Non cachare richieste POST, PUT, DELETE (calcoli, login, ecc.)
    if (request.method !== 'GET') {
        return;
    }
    
    // Non cachare richieste al backend Flask (calcoli, API, auth)
    if (url.pathname.startsWith('/calculate') || 
        url.pathname.startsWith('/fractal') ||
        url.pathname.startsWith('/fractal3d') ||
        url.pathname.startsWith('/api/') ||
        url.pathname.startsWith('/login') ||
        url.pathname.startsWith('/register') ||
        url.pathname.startsWith('/logout')) {
        return;
    }
    
    // Strategia: cache-first per risorse statiche CDN e icone
    if (url.pathname.startsWith('/static/') || 
        url.hostname.includes('cdn.') ||
        url.hostname.includes('cdnjs.') ||
        url.hostname.includes('jsdelivr.')) {
        
        event.respondWith(
            caches.match(request).then(function(cachedResponse) {
                if (cachedResponse) {
                    return cachedResponse;
                }
                
                return fetch(request).then(function(networkResponse) {
                    // Cache solo risposte valide
                    if (!networkResponse || networkResponse.status !== 200 || networkResponse.type === 'opaque') {
                        return networkResponse;
                    }
                    
                    const responseToCache = networkResponse.clone();
                    caches.open(RUNTIME_CACHE).then(function(cache) {
                        cache.put(request, responseToCache);
                    });
                    
                    return networkResponse;
                }).catch(function() {
                    // Offline: se non c'è in cache, restituisci un errore
                    return new Response('Risorsa non disponibile offline', {
                        status: 503,
                        statusText: 'Service Unavailable'
                    });
                });
            })
        );
        return;
    }
    
    // Per il resto: network-first con fallback alla cache
    event.respondWith(
        fetch(request).then(function(networkResponse) {
            // Cache le risposte valide
            if (networkResponse && networkResponse.status === 200 && networkResponse.type !== 'opaque') {
                const responseToCache = networkResponse.clone();
                caches.open(RUNTIME_CACHE).then(function(cache) {
                    cache.put(request, responseToCache);
                });
            }
            return networkResponse;
        }).catch(function() {
            // Offline: prova la cache
            return caches.match(request).then(function(cachedResponse) {
                if (cachedResponse) {
                    return cachedResponse;
                }
                
                // Se è una pagina HTML, restituisci una pagina offline
                if (request.headers.get('accept') && request.headers.get('accept').includes('text/html')) {
                    return caches.match('/');
                }
                
                return new Response('Offline', {
                    status: 503,
                    statusText: 'Service Unavailable'
                });
            });
        })
    );
});

// =============================================================================
// MESSAGGI
// =============================================================================
self.addEventListener('message', function(event) {
    if (event.data && event.data.type === 'SKIP_WAITING') {
        self.skipWaiting();
    }
});