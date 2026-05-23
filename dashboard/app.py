import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import shap
import joblib
import matplotlib.pyplot as plt
import os

# Page config
st.set_page_config(
    page_title="Shipment Delay Predictor",
    page_icon="🚚",
    layout="wide"
)

# Base path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load data and model
@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE_DIR, 'data', 'processed_data.csv'))

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE_DIR, 'models', 'xgb_model.pkl'))

df = load_data()
model = load_model()

X = df.drop(columns=['Reached.on.Time_Y.N'])
y = df['Reached.on.Time_Y.N']

# Sidebar
st.sidebar.title("🚚 Shipment Delay Predictor")
page = st.sidebar.radio("Navigation",
    ["Overview", "EDA Charts", "Predict a Shipment", "SHAP Insights"])

# ==================== PAGE 1 — OVERVIEW ====================
if page == "Overview":
    st.title("📦 Shipment Delay Dashboard")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Shipments", f"{len(df):,}")
    col2.metric("Delay Rate", f"{y.mean()*100:.1f}%")
    col3.metric("Avg Weight (gms)", f"{df['Weight_in_gms'].mean():.0f}")
    col4.metric("Avg Discount", f"{df['Discount_offered'].mean():.1f}%")

    st.markdown("---")
    st.subheader("⚠️ At-Risk Shipments")

    proba = model.predict_proba(X)[:, 1]
    df['Delay_Probability'] = proba
    at_risk = df[df['Delay_Probability'] > 0.7].sort_values(
        'Delay_Probability', ascending=False).head(20)

    st.dataframe(at_risk.style.background_gradient(
        subset=['Delay_Probability'], cmap='Reds'), use_container_width=True)

# ==================== PAGE 2 — EDA ====================
elif page == "EDA Charts":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")

    warehouse_map = {0:'A', 1:'B', 2:'C', 3:'D', 4:'F'}
    mode_map = {0:'Flight', 1:'Road', 2:'Ship'}

    df['Warehouse'] = df['Warehouse_block_enc'].map(warehouse_map)
    df['Shipment_Mode'] = df['Mode_of_Shipment_enc'].map(mode_map)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df.groupby('Warehouse')['Reached.on.Time_Y.N'].mean().reset_index(),
            x='Warehouse', y='Reached.on.Time_Y.N',
            title='Delay Rate by Warehouse Block',
            labels={'Reached.on.Time_Y.N': 'Delay Rate'},
            color='Warehouse',
            color_discrete_sequence=px.colors.qualitative.Bold,
            text_auto='.3f'  # type: ignore
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            df.groupby('Shipment_Mode')['Reached.on.Time_Y.N'].mean().reset_index(),
            x='Shipment_Mode', y='Reached.on.Time_Y.N',
            title='Delay Rate by Shipment Mode',
            labels={'Reached.on.Time_Y.N': 'Delay Rate'},
            color='Shipment_Mode',
            color_discrete_sequence=px.colors.qualitative.Safe,
            text_auto='.3f' # type: ignore
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(df, x='Weight_in_gms',
                       color='Reached.on.Time_Y.N',
                       barmode='overlay',
                       title='Weight Distribution by Delay Status',
                       labels={'Reached.on.Time_Y.N': 'Delayed',
                               'Weight_in_gms': 'Weight (gms)'},
                       color_discrete_map={0: '#00CC96', 1: '#EF553B'},
                       height=400)
    fig.update_layout(legend_title_text='Delayed')
    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(df, x='Discount_offered', y='Weight_in_gms',
                     color='Reached.on.Time_Y.N',
                     title='Discount vs Weight — Delay Pattern',
                     labels={'Reached.on.Time_Y.N': 'Delayed',
                             'Discount_offered': 'Discount (%)',
                             'Weight_in_gms': 'Weight (gms)'},
                     color_discrete_map={0: '#00CC96', 1: '#EF553B'},
                     opacity=0.6,
                     height=400)
    fig.update_layout(legend_title_text='Delayed')
    st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE 3 — PREDICT ====================
elif page == "Predict a Shipment":
    st.title("🔮 Predict a Shipment")
    st.markdown("Enter shipment details to predict delay probability")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        warehouse = st.selectbox("Warehouse Block", ['A', 'B', 'C', 'D', 'F'])
        shipment_mode = st.selectbox("Shipment Mode", ['Flight', 'Road', 'Ship'])
        customer_calls = st.slider("Customer Care Calls", 1, 7, 3)
        customer_rating = st.slider("Customer Rating", 1, 5, 3)
        cost = st.number_input("Cost of Product ($)", 50, 400, 200)

    with col2:
        prior_purchases = st.slider("Prior Purchases", 2, 10, 4)
        product_importance = st.selectbox("Product Importance", ['High', 'Low', 'Medium'])
        gender = st.selectbox("Gender", ['Female', 'Male'])
        discount = st.slider("Discount Offered (%)", 0, 65, 10)
        weight = st.number_input("Weight (gms)", 500, 8000, 3000)

    with col3:
        weight_bucket = 0 if weight < 2000 else (1 if weight < 4000 else 2)
        high_discount = 1 if discount > 40 else 0
        cost_per_gram = round(cost / weight, 4)
        engagement = prior_purchases + customer_rating

        st.info(f"**Weight Bucket:** {'Light' if weight_bucket==0 else 'Medium' if weight_bucket==1 else 'Heavy'}")
        st.info(f"**High Discount:** {'Yes ⚠️' if high_discount else 'No ✅'}")
        st.info(f"**Cost per gram:** {cost_per_gram}")
        st.info(f"**Engagement Score:** {engagement}")

    if st.button("🔮 Predict Delay Probability", type="primary"):
        # Encode manually
        warehouse_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'F': 4}
        mode_map = {'Flight': 0, 'Road': 1, 'Ship': 2}
        importance_map = {'High': 0, 'Low': 1, 'Medium': 2}
        gender_map = {'Female': 0, 'Male': 1}

        input_data = pd.DataFrame([{
            'Warehouse_block_enc': warehouse_map[warehouse],
            'Mode_of_Shipment_enc': mode_map[shipment_mode],
            'Customer_care_calls': customer_calls,
            'Customer_rating': customer_rating,
            'Cost_of_the_Product': cost,
            'Prior_purchases': prior_purchases,
            'Product_importance_enc': importance_map[product_importance],
            'Gender_enc': gender_map[gender],
            'Discount_offered': discount,
            'Weight_in_gms': weight,
            'Weight_bucket': weight_bucket,
            'High_discount': high_discount,
            'Cost_per_gram': cost_per_gram,
            'Engagement_score': engagement
        }])

        input_data = input_data[X.columns]
        proba = model.predict_proba(input_data)[0][1]

        st.markdown("---")
        if proba > 0.7:
            st.error(f"🚨 HIGH RISK — Delay Probability: {proba*100:.1f}%")
        elif proba > 0.5:
            st.warning(f"⚠️ MEDIUM RISK — Delay Probability: {proba*100:.1f}%")
        else:
            st.success(f"✅ LOW RISK — Delay Probability: {proba*100:.1f}%")

        # SHAP waterfall fix
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(input_data)

        st.subheader("🔍 Why this prediction?")
        fig, ax = plt.subplots()
        shap.waterfall_plot(shap.Explanation(
            values=shap_vals[0],
            base_values=explainer.expected_value,
            data=input_data.iloc[0].values,  # type: ignore
            feature_names=input_data.columns.tolist()
        ))
        st.pyplot(fig)

# ==================== PAGE 4 — SHAP ====================
elif page == "SHAP Insights":
    st.title("🔍 SHAP Global Insights")
    st.markdown("---")

    st.subheader("Feature Importance — Bar Plot")
    explainer = shap.TreeExplainer(model)
    X_sample = X.sample(500, random_state=42)
    shap_values = explainer.shap_values(X_sample)

    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    st.pyplot(fig)

    st.subheader("Beeswarm Plot")
    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, X_sample, plot_type="dot", show=False)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("🎯 Root Cause Analysis")
    st.markdown("""
    **Top 3 Delay Drivers:**
    1. 🔴 **Discount Offered** — High discounts signal low priority items
    2. 🟠 **Weight in grams** — Mid-range weight (2k–4k) almost always delayed
    3. 🟡 **Cost per gram** — Low value density = less urgency in handling

    **Business Rule:**
    > Flag shipments with Discount > 10% AND Weight between 2k–4k gms as HIGH RISK
    """)