import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

def load_data():
    return pd.read_csv(r'C:\Users\user\Downloads\house_price_rows.csv')

def load_model():
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

data = load_data()
model, scaler = load_model()

X = data.drop(columns=['price'])
y = data['price']

st.sidebar.title('Executive Control Panel')

st.sidebar.subheader('1. Select Base House')
row_id = st.sidebar.slider('Select CSV Row', 0, len(data) - 1, 0)

st.sidebar.divider()

st.sidebar.subheader("2. 'What-If' Scenario")
st.sidebar.write('Modify features to see price impact:')

new_sqft = st.sidebar.slider(
    'Change Sqft Living',
    int(X['sqft_living'].min()),
    int(X['sqft_living'].max()),
    int(X.loc[row_id, 'sqft_living']),
)

new_beds = st.sidebar.slider(
    'Change Bedrooms', 1, 10, int(X.loc[row_id, 'bedrooms'])
)

new_floors = st.sidebar.slider(
    'Change Floors', 1, 4, int(X.loc[row_id, 'floors'])
)

new_sqft_above = st.sidebar.slider(
    'Change Sqft Above',
    int(X['sqft_above'].min()),
    int(X['sqft_above'].max()),
    int(X.loc[row_id, 'sqft_above']),
)

new_sqft_basement = st.sidebar.slider(
    'Change Sqft Basement',
    int(X['sqft_basement'].min()),
    int(X['sqft_basement'].max()),
    int(X.loc[row_id, 'sqft_basement']),
)

new_view = st.sidebar.slider(
    'Change View (0-4)',
    int(X['view'].min()),
    int(X['view'].max()),
    int(X.loc[row_id, 'view']),
)

X_row = X.loc[[row_id]].copy()
y_actual = y.loc[row_id]

X_row_modified = X_row.copy()
X_row_modified['sqft_living'] = new_sqft
X_row_modified['bedrooms'] = new_beds
X_row_modified['floors'] = new_floors

X_row_scaled = scaler.transform(X_row_modified)

y_pred = model.predict(X_row_scaled)[0]

st.title('Strategic House Valuation Dashboard')

col1, col2, col3 = st.columns(3)
col1.metric('Predicted Price', f"${y_pred:,.0f}")
col2.metric('Orginal Price', f"${y_actual:,.0f}")
col3.metric(
    'Difference',
    f"${y_pred - y_actual:,.0f}",
    delta_color='normal',
)

st.subheader('Property Specifications')
st.dataframe(X_row_modified)

st.subheader('Strategic Price Drivers (SHAP Explanation)')

explainer = shap.LinearExplainer(model, scaler.transform(X))
shap_values = explainer.shap_values(X_row_scaled)

explanation = shap.Explanation(
    values=shap_values[0],
    base_values=explainer.expected_value,
    data=X_row_modified.values[0],
    feature_names=X.columns.tolist(),
)

fig, ax = plt.subplots(figsize=(10, 4))
shap.plots.waterfall(explanation, show=False)
st.pyplot(fig)
plt.close()