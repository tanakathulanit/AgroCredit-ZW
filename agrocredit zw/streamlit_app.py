import streamlit as st
from flask_bcrypt import Bcrypt
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func
from datetime import datetime
import json
import os
import sys
from flask import Flask # Import Flask

# sys.path.insert(0, os.path.dirname(__file__)) # __file__ is not defined in Colab interactive environment
from models.credit_engine import AgroCreditEngine, NATURAL_REGION_RISK, COMMODITY_VOLATILITY


# --- Global SQLAlchemy instance (will be initialized with app later) ---
db = SQLAlchemy()


# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="AGROCREDIT ZW",
    page_icon="🌱",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE MODELS (adapted for Streamlit, no Flask-Login UserMixin directly)
# Defined here so they are available when get_db_engine_and_bcrypt is called.
# ─────────────────────────────────────────────────────────────────────────────

class User(db.Model):
    __tablename__ = 'users'
    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(80),  unique=True, nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    full_name    = db.Column(db.String(150), nullable=False)
    role         = db.Column(db.String(30),  default='CREDIT_OFFICER')  # ADMIN, CREDIT_OFFICER, ANALYST
    branch       = db.Column(db.String(80),  default='Head Office')
    password     = db.Column(db.String(200), nullable=False)
    is_active    = db.Column(db.Boolean, default=True)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    applications = db.relationship('LoanApplication', backref='officer', lazy=True)

    # Streamlit specific properties (replace Flask-Login UserMixin)
    @property
    def is_authenticated(self):
        return True

    @property
    def is_active(self):
        return self.is_active

    @property
    def is_anonymous(self):
        return False

    def get_id(self):
        return str(self.id)


class LoanApplication(db.Model):
    __tablename__ = 'loan_applications'
    id                   = db.Column(db.Integer, primary_key=True)
    application_id       = db.Column(db.String(30), unique=True, nullable=False)
    officer_id           = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow)
    status               = db.Column(db.String(30), default='PENDING')

    # ── Farmer identity ────────────────────────────────────────────────
    farmer_name          = db.Column(db.String(150))
    farmer_id_number     = db.Column(db.String(30))
    farmer_phone         = db.Column(db.String(20))
    farmer_email         = db.Column(db.String(120))
    farmer_age           = db.Column(db.Integer)
    farming_experience   = db.Column(db.Float)
    province             = db.Column(db.String(50))
    district             = db.Column(db.String(50))

    # ── Credit score results ───────────────────────────────────────────
    credit_score         = db.Column(db.Integer)
    risk_grade           = db.Column(db.String(5))
    risk_label           = db.Column(db.String(30))
    decision             = db.Column(db.String(30))
    pd                   = db.Column(db.Float)
    lgd                  = db.Column(db.Float)
    ead                  = db.Column(db.Float)
    ecl_12m              = db.Column(db.Float)
    ecl_lifetime         = db.Column(db.Float)
    ifrs9_stage          = db.Column(db.Integer)
    recommended_rate     = db.Column(db.Float)
    max_loan_amount      = db.Column(db.Float)
    capital_requirement  = db.Column(db.Float)
    raroc                = db.Column(db.Float)

    # ── Loan details ───────────────────────────────────────────────────
    loan_amount          = db.Column(db.Float)
    loan_purpose         = db.Column(db.String(50))
    loan_tenor_months    = db.Column(db.Integer)
    currency             = db.Column(db.String(5))
    loan_interest_rate   = db.Column(db.Float)

    # ── Full JSON payload & results ────────────────────────────────────
    input_json           = db.Column(db.Text)
    result_json          = db.Column(db.Text)


# --- Database and Engine Initialization (using Streamlit's caching) ---
@st.cache_resource
def get_db_engine_and_bcrypt():
    db_path = 'sqlite:///agrocredit_zw.db'

    # Create a minimal Flask app instance for Flask-SQLAlchemy
    flask_app = Flask(__name__)
    flask_app.config['SQLALCHEMY_DATABASE_URI'] = db_path
    flask_app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False # Recommended to set to False

    # Initialize the globally defined SQLAlchemy instance with the Flask app
    db.init_app(flask_app)

    bcrypt_instance = Bcrypt()
    engine_instance = AgroCreditEngine()

    # Initialize db with app context and create tables
    with flask_app.app_context(): # Use the app's context
        db.create_all()
        # Create default admin if DB is empty
        if not User.query.first():
            pw = bcrypt_instance.generate_password_hash('Admin@2026').decode('utf-8')
            admin = User(username='admin', email='admin@agrocredit.zw',
                         full_name='System Administrator', role='ADMIN',
                         branch='Head Office', password=pw)
            db.session.add(admin)
            db.session.commit()
            st.success("Default admin created — username: admin | password: Admin@2026")

    return db, bcrypt_instance, engine_instance

db, bcrypt, engine = get_db_engine_and_bcrypt()


# --- Streamlit Session State for Authentication ---
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'user' not in st.session_state:
    st.session_state.user = None
