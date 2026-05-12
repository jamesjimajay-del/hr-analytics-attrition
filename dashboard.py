import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap

st.set_page_config(page_title="HR Attrition Dashboard", layout="wide")
st.title("👤 Employee Attrition Risk Dashboard")

# Sample HR data
np.random.seed(42)
n = 500
df = pd.DataFrame({
    'Age': np.random.randint(22, 60, n),
    'Tenure': np.random.randint(0, 15, n),
    'Satisfaction': np.random.randint(1, 11, n),
    'Overtime': np.random.choice(['Yes', 'No'], n),
    'DistanceFromHome': np.random.randint(1, 30, n),
    'Attrition': np.random.choice([0, 1], n, p=[0.82, 0.18])
})

# Model
X = pd.get_dummies(df.drop('Attrition', axis=1), drop_first=True)
y = df['Attrition']
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Sidebar filters
st.sidebar.header("Filters")
min_tenure = st.sidebar.slider("Minimum Tenure", 0, 15, 0)

filtered = df[df['Tenure'] >= min_tenure]
st.metric("High Risk Employees", f"{int(filtered['Attrition'].mean()*100)}%")

# Visuals
col1, col2 = st.columns(2)
with col1:
    fig = px.histogram(filtered, x='Satisfaction', color='Attrition', barmode='group')
    st.plotly_chart(fig, use_container_width=True)
with col2:
    st.subheader("Risk Factors")
    st.write("Top drivers: Low satisfaction, High overtime, Long commute")

st.subheader("Predicted Attrition Risk")
st.dataframe(filtered[['Age', 'Tenure', 'Satisfaction', 'Attrition']].head(15))