"""Assistente AI per Analytica CAS (Flask).

Installazione:  pip install groq
Chiave:         variabile d'ambiente GROQ_API_KEY (mai nel codice o nell'HTML)
Nell'app:       from ai_backend import registra_ai
                registra_ai(app, login_required)   # il tuo decoratore di login
"""
import time
from collections import defaultdict, deque
import groq
from flask import jsonify, request

MODELLO = "openai/gpt-oss-120b"
MAX_RICHIESTE = 20  # per indirizzo IP, ogni ora
SISTEMA = (
    "Sei l'assistente di Analytica CAS. Aiuti con la matematica, in italiano "
    "(o nella lingua dell'utente), con passaggi chiari e concisi. Scrivi le "
    "formule tra $...$ o $$...$$. Non usare Markdown. Se non sei sicuro, dillo."
)


def registra_ai(app, login_required):
    client = groq.Groq()
    richieste = defaultdict(deque)  # in memoria: vale per un solo processo

    @app.post("/api/ai")
    @login_required
    def assistente_ai():
        coda, ora = richieste[request.remote_addr], time.time()
        while coda and ora - coda[0] > 3600:
            coda.popleft()
        if len(coda) >= MAX_RICHIESTE:
            return jsonify(error="Limite orario raggiunto, riprova più tardi."), 429

        dati = request.get_json(silent=True) or {}
        messaggi = dati.get("messages")
        valido = (
            isinstance(messaggi, list)
            and 0 < len(messaggi) <= 11
            and all(
                isinstance(m, dict)
                and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str)
                and 0 < len(m["content"]) <= 8000
                for m in messaggi
            )
        )
        if not valido:
            return jsonify(error="Richiesta non valida o troppo lunga."), 400

        # il piano gratuito ha pochi token al minuto: scarta i messaggi più vecchi
        while len(messaggi) > 1 and sum(len(m["content"]) for m in messaggi) > 12000:
            messaggi = messaggi[2:] or messaggi[-1:]

        coda.append(ora)
        try:
            risposta = client.chat.completions.create(
                model=MODELLO,
                max_completion_tokens=2000,
                messages=[{"role": "system", "content": SISTEMA}]
                + [{"role": m["role"], "content": m["content"]} for m in messaggi],
            )
        except groq.RateLimitError:
            return jsonify(error="Quota gratuita esaurita per ora, riprova più tardi."), 429
        except groq.APIError:
            app.logger.exception("Errore API AI")
            return jsonify(error="Il servizio AI non è disponibile."), 502
        testo = risposta.choices[0].message.content
        return jsonify(reply=testo or "Nessuna risposta.")