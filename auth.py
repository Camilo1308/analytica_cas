"""
Blueprint per l'autenticazione.
Gestisce registrazione, login, logout, profilo.
"""

from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify
from flask_login import login_user, logout_user, login_required, current_user
from datetime import datetime
from models import db, User, History, SavedExpression
import os
auth_bp = Blueprint('auth', __name__)


# =============================================================================
# REGISTRAZIONE
# =============================================================================

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        
        username = (data.get('username') or '').strip()
        email = (data.get('email') or '').strip().lower()
        password = data.get('password') or ''
        password_confirm = data.get('password_confirm') or ''
        invite_code = (data.get('invite_code') or '').strip()
        
        errors = []
        
        # Verifica codice d'invito (se configurato)
        required_code = os.environ.get('INVITE_CODE', '').strip()
        if required_code and invite_code != required_code:
            errors.append('Codice d\'invito non valido o mancante')
        
        # Validazione
        if not username or len(username) < 3:
            errors.append('Username deve avere almeno 3 caratteri')
        if not username.isalnum() and not username.replace('_', '').isalnum():
            errors.append('Username può contenere solo lettere, numeri e underscore')
        if len(username) > 64:
            errors.append('Username troppo lungo (max 64)')
        
        if not email or '@' not in email:
            errors.append('Email non valida')
        if len(email) > 120:
            errors.append('Email troppo lunga')
        
        if len(password) < 8:
            errors.append('Password deve avere almeno 8 caratteri')
        if password != password_confirm:
            errors.append('Le password non coincidono')
        
        # Controllo unicità
        if User.query.filter_by(username=username).first():
            errors.append('Username già in uso')
        if User.query.filter_by(email=email).first():
            errors.append('Email già registrata')
        
        if errors:
            if request.is_json:
                return jsonify({'success': False, 'errors': errors}), 400
            for error in errors:
                flash(error, 'danger')
            return render_template('register.html')
        
        # Crea utente
        user = User(username=username, email=email)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        # Login automatico
        login_user(user)
        
        if request.is_json:
            return jsonify({
                'success': True,
                'user': user.to_dict(),
                'message': 'Registrazione completata!'
            })
        
        flash('Registrazione completata! Benvenuto!', 'success')
        return redirect(url_for('index'))
    
    return render_template('register.html')


# =============================================================================
# LOGIN
# =============================================================================

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        
        username_or_email = (data.get('username') or '').strip()
        password = data.get('password') or ''
        remember = bool(data.get('remember', False))
        
        if not username_or_email or not password:
            msg = 'Inserisci username/email e password'
            if request.is_json:
                return jsonify({'success': False, 'error': msg}), 400
            flash(msg, 'danger')
            return render_template('login.html')
        
        # Cerca per username o email
        user = User.query.filter(
            (User.username == username_or_email) | 
            (User.email == username_or_email.lower())
        ).first()
        
        if user is None or not user.check_password(password):
            msg = 'Credenziali non valide'
            if request.is_json:
                return jsonify({'success': False, 'error': msg}), 401
            flash(msg, 'danger')
            return render_template('login.html')
        
        # Login riuscito
        user.last_login = datetime.utcnow()
        db.session.commit()
        
        login_user(user, remember=remember)
        
        if request.is_json:
            return jsonify({
                'success': True,
                'user': user.to_dict(),
                'message': 'Login effettuato!'
            })
        
        flash(f'Benvenuto {user.username}!', 'success')
        
        # Redirect alla pagina richiesta originariamente
        next_page = request.args.get('next')
        if next_page and next_page.startswith('/'):
            return redirect(next_page)
        return redirect(url_for('index'))
    
    return render_template('login.html')


# =============================================================================
# LOGOUT
# =============================================================================

@auth_bp.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Sei uscito dal tuo account', 'info')
    return redirect(url_for('auth.login'))


# =============================================================================
# PROFILO
# =============================================================================

@auth_bp.route('/profile')
@login_required
def profile():
    # Statistiche
    total_history = current_user.history.count()
    total_saved = current_user.saved_exprs.count()
    
    recent_history = current_user.history.order_by(History.created_at.desc()).limit(10).all()
    
    return render_template('profile.html',
                          total_history=total_history,
                          total_saved=total_saved,
                          recent_history=recent_history)


@auth_bp.route('/api/profile', methods=['GET'])
@login_required
def api_profile():
    """Restituisce info utente in JSON."""
    return jsonify({
        'success': True,
        'user': current_user.to_dict(),
        'stats': {
            'total_calculations': current_user.total_calculations,
            'history_count': current_user.history.count(),
            'saved_count': current_user.saved_exprs.count()
        }
    })


@auth_bp.route('/api/profile/update', methods=['POST'])
@login_required
def api_profile_update():
    """Aggiorna le preferenze utente."""
    data = request.get_json()
    
    if 'theme' in data:
        if data['theme'] not in ['light', 'dark']:
            return jsonify({'success': False, 'error': 'Tema non valido'}), 400
        current_user.theme = data['theme']
    
    if 'precision' in data:
        try:
            p = int(data['precision'])
            if p < 1 or p > 15:
                raise ValueError
            current_user.precision = p
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': 'Precisione non valida (1-15)'}), 400
    
    if 'show_steps' in data:
        current_user.show_steps = bool(data['show_steps'])
    
    db.session.commit()
    
    return jsonify({
        'success': True,
        'user': current_user.to_dict(),
        'message': 'Preferenze aggiornate'
    })


@auth_bp.route('/api/profile/change_password', methods=['POST'])
@login_required
def api_change_password():
    """Cambia la password dell'utente."""
    data = request.get_json()
    
    current_password = data.get('current_password') or ''
    new_password = data.get('new_password') or ''
    confirm_password = data.get('confirm_password') or ''
    
    if not current_user.check_password(current_password):
        return jsonify({'success': False, 'error': 'Password attuale errata'}), 400
    
    if len(new_password) < 8:
        return jsonify({'success': False, 'error': 'Nuova password troppo corta (min 8)'}), 400
    
    if new_password != confirm_password:
        return jsonify({'success': False, 'error': 'Le nuove password non coincidono'}), 400
    
    current_user.set_password(new_password)
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Password cambiata con successo'})


# =============================================================================
# CRONOLOGIA
# =============================================================================

@auth_bp.route('/api/history', methods=['GET'])
@login_required
def api_history():
    """Restituisce la cronologia dell'utente."""
    limit = min(int(request.args.get('limit', 20)), 100)
    offset = max(int(request.args.get('offset', 0)), 0)
    
    items = current_user.history.order_by(History.created_at.desc())\
                .offset(offset).limit(limit).all()
    
    total = current_user.history.count()
    
    return jsonify({
        'success': True,
        'items': [item.to_dict() for item in items],
        'total': total,
        'offset': offset,
        'limit': limit
    })


@auth_bp.route('/api/history', methods=['POST'])
@login_required
def api_history_add():
    """Aggiunge un elemento alla cronologia."""
    data = request.get_json()
    
    action = (data.get('action') or '').strip()
    expression = (data.get('expression') or '').strip()
    result = (data.get('result') or '').strip()
    
    if not action or not expression:
        return jsonify({'success': False, 'error': 'Dati mancanti'}), 400
    
    # Limita lunghezza
    expression = expression[:500]
    result = result[:1000]
    
    item = History(
        user_id=current_user.id,
        action=action,
        expression=expression,
        result=result
    )
    
    current_user.total_calculations = (current_user.total_calculations or 0) + 1
    
    db.session.add(item)
    db.session.commit()
    
    # Mantieni solo gli ultimi 100 elementi per utente
    excess = current_user.history.count() - 100
    if excess > 0:
        old_items = current_user.history.order_by(History.created_at.asc()).limit(excess).all()
        for old in old_items:
            db.session.delete(old)
        db.session.commit()
    
    return jsonify({
        'success': True,
        'item': item.to_dict(),
        'total_calculations': current_user.total_calculations
    })


@auth_bp.route('/api/history', methods=['DELETE'])
@login_required
def api_history_clear():
    """Cancella tutta la cronologia dell'utente."""
    current_user.history.delete()
    db.session.commit()
    return jsonify({'success': True, 'message': 'Cronologia cancellata'})


@auth_bp.route('/api/history/<int:item_id>', methods=['DELETE'])
@login_required
def api_history_delete(item_id):
    """Cancella un singolo elemento dalla cronologia."""
    item = History.query.filter_by(id=item_id, user_id=current_user.id).first()
    if not item:
        return jsonify({'success': False, 'error': 'Elemento non trovato'}), 404
    
    db.session.delete(item)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Elemento cancellato'})


# =============================================================================
# ESPRESSIONI SALVATE
# =============================================================================

@auth_bp.route('/api/saved', methods=['GET'])
@login_required
def api_saved_list():
    items = current_user.saved_exprs.order_by(SavedExpression.updated_at.desc()).all()
    return jsonify({
        'success': True,
        'items': [item.to_dict() for item in items]
    })


@auth_bp.route('/api/saved', methods=['POST'])
@login_required
def api_saved_create():
    data = request.get_json()
    
    name = (data.get('name') or '').strip()[:100]
    expression = (data.get('expression') or '').strip()[:500]
    notes = (data.get('notes') or '').strip()[:1000]
    
    if not name or not expression:
        return jsonify({'success': False, 'error': 'Nome ed espressione richiesti'}), 400
    
    item = SavedExpression(
        user_id=current_user.id,
        name=name,
        expression=expression,
        notes=notes or None
    )
    
    db.session.add(item)
    db.session.commit()
    
    return jsonify({'success': True, 'item': item.to_dict()})


@auth_bp.route('/api/saved/<int:item_id>', methods=['DELETE'])
@login_required
def api_saved_delete(item_id):
    item = SavedExpression.query.filter_by(id=item_id, user_id=current_user.id).first()
    if not item:
        return jsonify({'success': False, 'error': 'Elemento non trovato'}), 404
    
    db.session.delete(item)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Espressione cancellata'})