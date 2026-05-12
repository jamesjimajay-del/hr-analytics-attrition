# 👤 HR Analytics: Employee Attrition Prediction

**Business Problem:** A tech company is experiencing high employee turnover (18%). This project builds a predictive model to identify employees at risk of leaving and provides actionable insights.

## Project Deliverables
- Comprehensive EDA on HR dataset
- Feature engineering (tenure, satisfaction scores, etc.)
- Predictive model: **Logistic Regression + Random Forest**
- Model explainability with **SHAP values**
- Interactive **Streamlit dashboard** for HR team
- Retention strategy recommendations

## Key Findings
- Top attrition drivers: Low satisfaction, overtime, distance from home
- High-risk group: Employees with < 2 years tenure + low engagement
- Model accuracy: **87%** (AUC: 0.91)

## Tech Stack
Python • Pandas • Scikit-learn • SHAP • Streamlit • Plotly

## How to Run
```bash
git clone https://github.com/jamesjimajay-del/hr-analytics-attrition.git
pip install -r requirements.txt
streamlit run dashboard.py
# or
jupyter notebook analysis.ipynb
```

## Business Recommendations
1. Improve work-life balance for high-risk employees
2. Launch mentorship program for new hires
3. Review compensation for mid-level engineers

**Data Analyst / People Analytics Portfolio Project** | 2026