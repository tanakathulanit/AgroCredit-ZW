"""
AGROCREDIT ZW — Main Application
Production-Grade Agricultural Credit Risk Management System
Reserve Bank of Zimbabwe (RBZ) / IFRS 9 / Basel III Compliant
"""

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func
from datetime import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from models.credit_engine import AgroCreditEngine, NATURAL_REGION_RISK, COMMODITY_VOLATILITY

app = Flask(__name__, template_folder='templates')
app.config['SECRET_KEY']                  = os.environ.get('SECRET_KEY', 'AGROCREDIT-ZW-2026-PROD')
app.config['SQLALCHEMY_DATABASE_URI']     = 'sqlite:///agrocredit_zw.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db           = SQLAlchemy(app)
bcrypt       = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view         = 'login'
login_manager.login_message      = 'Please log in to access AgroCredit ZW.'
login_manager.login_message_category = 'info'

engine = AgroCreditEngine()


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE MODELS
# ─────────────────────────────────────────────────────────────────────────────

class User(UserMixin, db.Model):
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


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ─────────────────────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user     = User.query.filter_by(username=username).first()
        if user and user.is_active and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            return redirect(request.args.get('next') or url_for('dashboard'))
        flash('Invalid credentials. Please try again.', 'danger')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username  = request.form.get('username', '').strip()
        email     = request.form.get('email', '').strip()
        full_name = request.form.get('full_name', '').strip()
        branch    = request.form.get('branch', 'Head Office').strip()
        password  = request.form.get('password', '')
        confirm   = request.form.get('confirm_password', '')

        if password != confirm:
            flash('Passwords do not match.', 'danger')
            return redirect(url_for('register'))
        if len(password) < 8:
            flash('Password must be at least 8 characters.', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))

        hashed = bcrypt.generate_password_hash(password).decode('utf-8')
        user   = User(username=username, email=email, full_name=full_name,
                      branch=branch, password=hashed)
        db.session.add(user)
        db.session.commit()
        flash('Account created successfully. Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


# ─────────────────────────────────────────────────────────────────────────────
# CORE APPLICATION ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    apps   = LoanApplication.query.filter_by(officer_id=current_user.id).all()
    total  = len(apps)
    approved   = sum(1 for a in apps if 'APPROVE' in (a.decision or ''))
    declined   = sum(1 for a in apps if a.decision == 'DECLINE')
    committee  = sum(1 for a in apps if a.decision == 'REFER_TO_COMMITTEE')
    total_ecl  = sum(a.ecl_12m or 0 for a in apps)
    avg_score  = int(sum(a.credit_score or 0 for a in apps) / total) if total else 0
    avg_pd     = round(sum(a.pd or 0 for a in apps) / total * 100, 2) if total else 0
    recent     = sorted(apps, key=lambda x: x.created_at, reverse=True)[:8]

    # Grade distribution
    grade_dist = {}
    for a in apps:
        g = a.risk_grade or 'N/A'
        grade_dist[g] = grade_dist.get(g, 0) + 1

    # Stage distribution (IFRS 9)
    stage_dist = {1: 0, 2: 0, 3: 0}
    for a in apps:
        s = a.ifrs9_stage or 1
        stage_dist[s] = stage_dist.get(s, 0) + 1

    return render_template('dashboard.html',
        total=total, approved=approved, declined=declined,
        committee=committee, total_ecl=total_ecl, avg_score=avg_score,
        avg_pd=avg_pd, recent=recent, grade_dist=grade_dist,
        stage_dist=stage_dist, username=current_user.full_name)


@app.route('/assessment', methods=['GET', 'POST'])
@login_required
def assessment():
    if request.method == 'POST':
        return _process_assessment(request.form)
    return render_template('assessment.html',
        username=current_user.full_name,
        natural_regions=NATURAL_REGION_RISK,
        commodities=list(COMMODITY_VOLATILITY.keys()))


def _process_assessment(form):
    """Process the credit assessment form and return result page."""
    try:
        # Collect all form fields into dict (cast types)
        data = {k: v for k, v in form.items()}

        # Type coercions
        float_fields = ['annual_farm_revenue', 'off_farm_income', 'loan_amount',
                        'loan_interest_rate', 'collateral_value', 'net_worth',
                        'total_assets', 'total_liabilities', 'savings_balance',
                        'other_annual_debt_service', 'km_to_market', 'undrawn_facility',
                        'irrigated_area_pct', 'yield_vs_regional_avg', 'productive_asset_pct',
                        'insured_value_pct', 'cash_buffer_months']
        int_fields   = ['loan_tenor_months', 'num_enterprises', 'credit_hist_years',
                        'banking_relationship_years', 'years_since_default',
                        'farmer_age', 'days_past_due']

        for f in float_fields:
            data[f] = float(data.get(f, 0) or 0)
        for f in int_fields:
            data[f] = int(float(data.get(f, 0) or 0))

        # Validate critical fields
        if data['loan_amount'] <= 0:
            flash('Loan amount must be greater than zero.', 'danger')
            return redirect(url_for('assessment'))
        if data['annual_farm_revenue'] < 0:
            flash('Annual farm revenue cannot be negative.', 'danger')
            return redirect(url_for('assessment'))

        # Run credit engine
        result = engine.score(data)

        # Persist to database
        rec = LoanApplication(
            application_id      = result.application_id,
            officer_id          = current_user.id,
            status              = 'ASSESSED',
            farmer_name         = data.get('farmer_name', 'N/A'),
            farmer_id_number    = data.get('farmer_id_number', ''),
            farmer_phone        = data.get('farmer_phone', ''),
            farmer_email        = data.get('farmer_email', ''),
            farmer_age          = data.get('farmer_age', 0),
            farming_experience  = data.get('farming_experience', 0),
            province            = data.get('province', ''),
            district            = data.get('district', ''),
            credit_score        = result.total_score,
            risk_grade          = result.risk_grade,
            risk_label          = result.risk_label,
            decision            = result.decision,
            pd                  = result.pd,
            lgd                 = result.lgd,
            ead                 = result.ead,
            ecl_12m             = result.ecl_12m,
            ecl_lifetime        = result.ecl_lifetime,
            ifrs9_stage         = result.ifrs9_stage,
            recommended_rate    = result.recommended_rate,
            max_loan_amount     = result.max_loan_amount,
            capital_requirement = result.capital_requirement,
            raroc               = result.raroc,
            loan_amount         = data['loan_amount'],
            loan_purpose        = data.get('loan_purpose', ''),
            loan_tenor_months   = data.get('loan_tenor_months', 12),
            currency            = data.get('currency', 'USD'),
            loan_interest_rate  = data.get('loan_interest_rate', 0),
            input_json          = json.dumps(data),
            result_json         = json.dumps({
                'score': result.total_score,
                'grade': result.risk_grade,
                'pd': result.pd,
                'lgd': result.lgd,
                'ead': result.ead,
                'ecl_12m': result.ecl_12m,
                'decision': result.decision,
            }),
        )
        db.session.add(rec)
        db.session.commit()

        return render_template('result.html',
            r=result, data=data, username=current_user.full_name)

    except Exception as e:
        flash(f'Assessment error: {e}', 'danger')
        return redirect(url_for('assessment'))


@app.route('/portfolio')
@login_required
def portfolio():
    apps = LoanApplication.query.all()

    total_exposure     = sum(a.ead or 0 for a in apps)
    total_ecl_12m      = sum(a.ecl_12m or 0 for a in apps)
    total_ecl_lt       = sum(a.ecl_lifetime or 0 for a in apps)
    total_capital      = sum(a.capital_requirement or 0 for a in apps)
    avg_pd             = (sum(a.pd or 0 for a in apps) / len(apps) * 100) if apps else 0
    avg_score          = int(sum(a.credit_score or 0 for a in apps) / len(apps)) if apps else 0

    # Grade breakdown
    grade_table = {}
    for a in apps:
        g = a.risk_grade or 'N/A'
        if g not in grade_table:
            grade_table[g] = {'count': 0, 'exposure': 0, 'ecl': 0}
        grade_table[g]['count']    += 1
        grade_table[g]['exposure'] += a.ead or 0
        grade_table[g]['ecl']      += a.ecl_12m or 0

    # IFRS 9 staging
    stage_table = {1: {'count': 0, 'exposure': 0, 'ecl': 0},
                   2: {'count': 0, 'exposure': 0, 'ecl': 0},
                   3: {'count': 0, 'exposure': 0, 'ecl': 0}}
    for a in apps:
        s = a.ifrs9_stage or 1
        stage_table[s]['count']    += 1
        stage_table[s]['exposure'] += a.ead or 0
        stage_table[s]['ecl']      += a.ecl_12m or 0

    return render_template('portfolio.html',
        apps=apps, total_exposure=total_exposure,
        total_ecl_12m=total_ecl_12m, total_ecl_lt=total_ecl_lt,
        total_capital=total_capital, avg_pd=round(avg_pd, 2),
        avg_score=avg_score, grade_table=grade_table,
        stage_table=stage_table, username=current_user.full_name)


@app.route('/application/<int:app_id>')
@login_required
def view_application(app_id):
    app_rec = LoanApplication.query.get_or_404(app_id)
    input_data = json.loads(app_rec.input_json or '{}')
    result = engine.score(input_data)
    return render_template('result.html', r=result, data=input_data,
                           username=current_user.full_name, readonly=True)


@app.route('/delete_application/<int:app_id>', methods=['POST'])
@login_required
def delete_application(app_id):
    rec = LoanApplication.query.get_or_404(app_id)
    if rec.officer_id != current_user.id and current_user.role != 'ADMIN':
        flash('Unauthorised.', 'danger')
        return redirect(url_for('dashboard'))
    db.session.delete(rec)
    db.session.commit()
    flash('Application deleted.', 'success')
    return redirect(url_for('dashboard'))


@app.route('/api/score_summary', methods=['POST'])
@login_required
def api_score_summary():
    """Live JSON score preview (called by JS on form change)."""
    try:
        data = request.get_json() or {}
        for k in ['loan_amount', 'annual_farm_revenue', 'off_farm_income',
                  'collateral_value', 'net_worth', 'total_assets',
                  'total_liabilities', 'savings_balance', 'irrigated_area_pct',
                  'yield_vs_regional_avg', 'km_to_market', 'loan_interest_rate',
                  'productive_asset_pct', 'insured_value_pct',
                  'other_annual_debt_service', 'cash_buffer_months']:
            data[k] = float(data.get(k, 0) or 0)
        for k in ['loan_tenor_months', 'num_enterprises', 'credit_hist_years',
                  'banking_relationship_years', 'years_since_default']:
            data[k] = int(float(data.get(k, 0) or 0))
        result = engine.score(data)
        return jsonify({
            'score': result.total_score,
            'grade': result.risk_grade,
            'label': result.risk_label,
            'color': result.grade_color,
            'pd':    round(result.pd * 100, 2),
            'decision': result.decision,
            'rate': result.recommended_rate,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        # Create default admin if DB is empty
        if not User.query.first():
            pw = bcrypt.generate_password_hash('Admin@2026').decode('utf-8')
            admin = User(username='admin', email='admin@agrocredit.zw',
                         full_name='System Administrator', role='ADMIN',
                         branch='Head Office', password=pw)
            db.session.add(admin)
            db.session.commit()
            print("Default admin created — username: admin | password: Admin@2026")
    app.run(debug=False, port=5000)
