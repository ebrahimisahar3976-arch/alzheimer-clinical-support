# ============================================================
# 🧠 Alzheimer's Clinical Support
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Alzheimer's Clinical Support",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .prediction-positive {
        background: linear-gradient(135deg, #f85032 0%, #e73827 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .prediction-negative {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    rf = joblib.load('rf_model.pkl')
    lr = joblib.load('lr_model.pkl')
    gb = joblib.load('gb_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('feature_names.pkl')
    results = joblib.load('model_results.pkl')
    return rf, lr, gb, scaler, features, results

@st.cache_data
def load_data():
    return pd.read_csv('alzheimer_dataset.csv')

rf_model, lr_model, gb_model, scaler, feature_names, model_results = load_models()
df = load_data()

with st.sidebar:
    st.markdown("## 🧠 Alzheimer's AI")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔬 Diagnosis", "📊 Analytics", "🤖 Model Info", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#888; font-size:0.85rem;'>"
        "Built with Streamlit & scikit-learn</div>",
        unsafe_allow_html=True
    )

# ============================================================
# 🏠 HOME
# ============================================================
if page == "🏠 Home":
    st.markdown('<div class="main-header">🧠 Alzheimer\'s Clinical Support</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Clinical Decision Support System</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    best_acc = max(model_results.values())
    with col1:
        st.metric("📊 Dataset Size", "2,000 patients", "20 features")
    with col2:
        st.metric("🎯 Best Accuracy", f"{best_acc*100:.2f}%", "Logistic Regression")
    with col3:
        st.metric("🤖 Models Trained", "3 algorithms", "LR · RF · GB")

    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### 🎯 About This Platform
        This platform uses machine learning to assist in early detection of Alzheimer's disease
        based on 20 clinical, cognitive, imaging, and biomarker features.

        #### 🔍 Key Features
        - Real-time Diagnosis: Enter patient data → instant prediction
        - Multiple Models: Logistic Regression, Random Forest, Gradient Boosting
        - Analytics Dashboard: Explore dataset patterns and correlations
        - Transparency: Understand which features drive predictions

        #### 🧬 Scientific Basis
        Features validated by medical research:
        - Cognitive tests (MMSE, CDR, ADAS-Cog)
        - Brain imaging (Hippocampus volume, Ventricle size)
        - Biomarkers (Amyloid-Beta, Tau protein, APOE ε4)
        - Demographics (Age, Family history, Education)
        """)
    with col2:
        st.markdown("### 📈 Model Performance")
        for name, acc in model_results.items():
            st.progress(acc, text=f"{name}: {acc*100:.2f}%")

    st.markdown("---")
    st.info("⚠️ Disclaimer: This is a research/educational tool. Not intended for real clinical diagnosis.")

# ============================================================
# 🔬 DIAGNOSIS
# ============================================================
elif page == "🔬 Diagnosis":
    st.markdown("## 🔬 Patient Diagnosis")
    st.markdown("Enter patient information below to get an instant Alzheimer's risk prediction.")

    with st.form("diagnosis_form"):
        st.markdown("### 👤 Demographics")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", 55, 90, 70)
        gender = c2.selectbox("Gender", ["Female", "Male"])
        education = c3.number_input("Education (years)", 0, 20, 12)
        bmi = c4.number_input("BMI", 15.0, 40.0, 26.0, step=0.1)

        st.markdown("### 🧠 Cognitive Tests")
        c1, c2, c3 = st.columns(3)
        mmse = c1.slider("MMSE Score (0-30)", 0, 30, 25)
        cdr = c2.selectbox("CDR Score", [0.0, 0.5, 1.0, 2.0, 3.0], index=1)
        adas = c3.number_input("ADAS-Cog Score", 0.0, 70.0, 20.0, step=0.5)

        c1, c2, c3 = st.columns(3)
        memory = c1.slider("Memory Test (0-20)", 0, 20, 15)
        attention = c2.slider("Attention Test (0-20)", 0, 20, 15)
        depression = c3.slider("Depression Score (0-15)", 0, 15, 5)

        st.markdown("### 🧬 Brain Imaging (MRI)")
        c1, c2, c3 = st.columns(3)
        hippocampus = c1.number_input("Hippocampus Volume (mm³)", 1500, 4500, 3000, step=50)
        brain = c2.number_input("Brain Volume (cm³)", 900, 1500, 1200, step=10)
        cortical = c3.number_input("Cortical Thickness (mm)", 1.5, 3.5, 2.5, step=0.05)

        c1, c2 = st.columns(2)
        wmh = c1.number_input("White Matter Hyperintensities", 0, 50, 15)
        ventricle = c2.number_input("Ventricle Size (mm)", 10.0, 60.0, 30.0, step=0.5)

        st.markdown("### 🧪 Biomarkers")
        c1, c2, c3 = st.columns(3)
        amyloid = c1.number_input("Amyloid-Beta (pg/mL)", 200.0, 1200.0, 600.0, step=10.0)
        tau = c2.number_input("Tau Protein (pg/mL)", 50.0, 700.0, 300.0, step=10.0)
        apoe = c3.selectbox("APOE ε4 Allele", ["No (0)", "Yes (1)"])

        st.markdown("### 🏃 Lifestyle")
        c1, c2 = st.columns(2)
        family = c1.selectbox("Family History", ["No", "Yes"])
        activity = c2.slider("Physical Activity (days/week)", 0, 7, 3)

        submitted = st.form_submit_button("🔍 Analyze Patient")

    if submitted:
        input_data = pd.DataFrame([[
            age, 1 if gender == "Male" else 0, education, bmi,
            1 if family == "Yes" else 0, mmse, cdr, adas, memory, attention,
            hippocampus, brain, cortical, wmh, ventricle,
            amyloid, tau, 1 if apoe.startswith("Yes") else 0, depression, activity
        ]], columns=feature_names)

        scaled = scaler.transform(input_data)
        pred_rf = rf_model.predict(scaled)[0]
        prob_rf = rf_model.predict_proba(scaled)[0][1]
        pred_lr = lr_model.predict(scaled)[0]
        prob_lr = lr_model.predict_proba(scaled)[0][1]
        pred_gb = gb_model.predict(scaled)[0]
        prob_gb = gb_model.predict_proba(scaled)[0][1]

        st.markdown("---")
        st.markdown("## 📋 Diagnosis Result")

        if pred_rf == 1:
            st.markdown(f"""
            <div class="prediction-positive">
                <h2>⚠️ High Risk of Alzheimer's</h2>
                <p style="font-size:1.5rem; font-weight:bold;">Confidence: {prob_rf*100:.1f}%</p>
                <p>This patient shows features consistent with Alzheimer's disease.<br>Please refer to a specialist for further evaluation.</p>
</div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-negative">
                <h2>✅ Low Risk of Alzheimer's</h2>
                <p style="font-size:1.5rem; font-weight:bold;">Confidence: {(1-prob_rf)*100:.1f}%</p>
                <p>This patient does not show significant Alzheimer's markers.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 🤖 All Models' Predictions")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Logistic Regression",
                      "Alzheimer" if pred_lr else "Healthy",
                      f"{prob_lr*100:.1f}% prob")
        with c2:
            st.metric("Random Forest",
                      "Alzheimer" if pred_rf else "Healthy",
                      f"{prob_rf*100:.1f}% prob")
        with c3:
            st.metric("Gradient Boosting",
                      "Alzheimer" if pred_gb else "Healthy",
                      f"{prob_gb*100:.1f}% prob")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_rf * 100,
            title={'text': "Alzheimer's Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#e73827" if prob_rf > 0.5 else "#38ef7d"},
                'steps': [
                    {'range': [0, 33], 'color': '#d4f5d4'},
                    {'range': [33, 66], 'color': '#fff3cd'},
                    {'range': [66, 100], 'color': '#f8d7da'}
                ],
            }
        ))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 📊 ANALYTICS
# ============================================================
elif page == "📊 Analytics":
    st.markdown("## 📊 Dataset Analytics")
    st.markdown("Explore patterns in the training dataset.")

    tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔥 Correlations", "🎯 Target Balance"])

    with tab1:
        st.markdown("### Feature Distributions by Class")
        feature = st.selectbox("Choose feature:", feature_names,
                                index=feature_names.index('MMSE_Score'))
        fig = px.histogram(df, x=feature, color='Alzheimer',
                           barmode='overlay', nbins=30,
                           color_discrete_map={0: '#38ef7d', 1: '#e73827'})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Summary Statistics")
        st.dataframe(df.describe().T.round(2), use_container_width=True)

    with tab2:
        st.markdown("### Correlation Heatmap")
        corr = df.corr()
        fig = px.imshow(corr, color_continuous_scale='RdBu_r',
                        aspect='auto', zmin=-1, zmax=1)
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Target Distribution")
        c1, c2 = st.columns(2)
        with c1:
            counts = df['Alzheimer'].value_counts()
            fig = px.pie(values=counts.values, names=['Healthy', 'Alzheimer'],
                         color_discrete_sequence=['#38ef7d', '#e73827'])
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.metric("Total Samples", f"{len(df):,}")
            st.metric("Healthy", f"{counts.get(0, 0):,}")
            st.metric("Alzheimer", f"{counts.get(1, 0):,}")

# ============================================================
# 🤖 MODEL INFO
# ============================================================
elif page == "🤖 Model Info":
    st.markdown("## 🤖 Model Performance")

    c1, c2, c3 = st.columns(3)
    for col, (name, acc) in zip([c1, c2, c3], model_results.items()):
        col.metric(name, f"{acc*100:.2f}%")
        st.markdown("### 📊 Accuracy Comparison")
    fig = px.bar(x=list(model_results.keys()),
                 y=[v*100 for v in model_results.values()],
                 color=list(model_results.keys()),
                 color_discrete_sequence=['#667eea', '#764ba2', '#f093fb'],
                 labels={'x': 'Model', 'y': 'Accuracy (%)'})
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🎯 Feature Importance (Random Forest)")
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True).tail(15)
    fig = px.barh(x=importances.values, y=importances.index,
                  orientation='h', color=importances.values,
                  color_continuous_scale='Viridis',
                  labels={'x': 'Importance', 'y': 'Feature'})
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ℹ️ ABOUT
# ============================================================
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Project")
    st.markdown("""
    ### 🧠 Alzheimer's Detection Support

    An end-to-end machine learning project for early Alzheimer's detection.

    #### 🛠 Tech Stack
    - Python 3.10+
    - scikit-learn — ML algorithms
    - Streamlit — Web interface
    - Plotly — Interactive visualizations
    - pandas / numpy — Data processing

    #### 🧪 Models
    - Logistic Regression (best performer, ~94%)
    - Random Forest
    - Gradient Boosting

    #### 📊 Dataset
    - 2,000 synthetic patient samples
    - 20 clinical features
    - Balanced classes (50/50)

    #### 👨‍💻 Author
    Built as a portfolio project demonstrating end-to-end ML pipeline.

    #### 📬 Contact
    Connect with me on LinkedIn · GitHub
    """)
        