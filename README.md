# AgroCredit-ZW
An enterprise agricultural credit risk management and portfolio analytics platform for Zimbabwean financial institutions. Integrates IFRS 9 ECL staging, Basel III IRB metrics, and agro-ecological region modeling for real-time PD, LGD, EAD, and RAROC scoring.

# AgroCreditZW 🌾
> **Enterprise Agricultural Credit Risk Management & Portfolio Analytics System**

AgroCreditZW is an enterprise credit risk assessment engine tailored for banking institutions, microfinance firms, and agricultural lenders in Zimbabwe. The platform combines machine learning risk modeling with regulatory financial standards (**IFRS 9**, **Basel III**, and **Reserve Bank of Zimbabwe** directives) to calculate real-time credit metrics and expected losses for agricultural exposures.

---

## ⚡ Core Capabilities & Regulatory Compliance

* **IFRS 9 Compliant ECL Engine:**
  * **Staging Logic:** Automated classification into **Stage 1** (12-month ECL), **Stage 2** (Lifetime ECL - Significant Increase in Credit Risk / SICR), and **Stage 3** (Lifetime ECL - Credit Impaired / Default).
  * **ECL Calculation:** Quantitative Expected Credit Loss modeling using $ECL = PD \times LGD \times EAD$.

* **Basel III Capital Adequacy:**
  * **IRB Risk Weights:** Internal Ratings-Based assessment for agricultural loan portfolios.
  * **Risk-Weighted Assets (RWA):** Real-time RWA calculation to support regulatory capital reserve planning.

* **Zimbabwe Agro-Ecological Risk Modeling:**
  * Risk scoring calibrated to **Zimbabwe Natural Regions (Regions I through V)**.
  * Enterprise-specific risk adjustments (e.g., Poultry/Broiler, Tobacco, Maize, Horticulture, and Livestock).

* **Real-Time Risk & Financial Metrics:**
  * **PD:** Probability of Default (12-Month & Lifetime)
  * **LGD:** Loss Given Default (adjusting for collateral type and recovery rates)
  * **EAD:** Exposure at Default
  * **RAROC:** Risk-Adjusted Return on Capital

* **Auditability & Reporting:**
  * Comprehensive assessment log and historical audit trail for portfolio risk reviews.

---

## 📂 Repository Structure

```text
agrorisk/
├── app.py                # Main Flask application & risk scoring logic
├── requirements.txt      # Python dependencies
├── .env.example          # Template for environment configuration
├── static/
│   ├── css/
│   │   └── style.css     # Interface styles & responsive layout
│   └── js/
│       └── script.js    # Interactive charts & frontend logic
└── templates/
    ├── base.html         # Base template (navigation, footer, shell)
    ├── index.html        # Credit evaluation dashboard & input form
    ├── result.html       # Risk metrics summary (PD, LGD, EAD, ECL, RAROC)
    ├── history.html      # Portfolio audit trail & loan log
    ├── about.html        # Regulatory framework & methodology documentation
    ├── login.html        # Authentication view
    ├── register.html     # User onboarding view
    └── error.html        # Application error handling page
