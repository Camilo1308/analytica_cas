"""
Modelli database per il CAS multi-utente.
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """Modello utente."""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    
    # Info profilo
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    
    # Preferenze
    theme = db.Column(db.String(10), default='light')  # 'light' | 'dark'
    precision = db.Column(db.Integer, default=6)
    show_steps = db.Column(db.Boolean, default=False)
    
    # Contatori
    total_calculations = db.Column(db.Integer, default=0)
    
    # Relazioni
    history = db.relationship('History', backref='user', lazy='dynamic', 
                              cascade='all, delete-orphan')
    saved_exprs = db.relationship('SavedExpression', backref='user', lazy='dynamic',
                                   cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'theme': self.theme,
            'precision': self.precision,
            'show_steps': self.show_steps,
            'total_calculations': self.total_calculations
        }
    
    def __repr__(self):
        return f'<User {self.username}>'


class History(db.Model):
    """Cronologia dei calcoli per utente."""
    __tablename__ = 'history'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    action = db.Column(db.String(50), nullable=False)
    expression = db.Column(db.String(500), nullable=False)
    result = db.Column(db.String(1000), nullable=False)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'action': self.action,
            'expression': self.expression,
            'result': self.result,
            'created_at': self.created_at.isoformat()
        }
    
    def __repr__(self):
        return f'<History {self.action}: {self.expression[:30]}>'


class SavedExpression(db.Model):
    """Espressioni salvate dall'utente."""
    __tablename__ = 'saved_expressions'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    name = db.Column(db.String(100), nullable=False)
    expression = db.Column(db.String(500), nullable=False)
    notes = db.Column(db.Text)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'expression': self.expression,
            'notes': self.notes,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }
    
    def __repr__(self):
        return f'<SavedExpression {self.name}>'