
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, cohen_kappa_score, accuracy_score

st.set_page_config(page_title="AgriVision AI", page_icon="🌾", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .hero {
         background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 50%, #40916c 100%);
        padding: 2.5rem 2.5rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero-title { font-size: 2.2rem; font-weight: 800; margin: 0; color: white; }
    .hero-subtitle { font-size: 1.05rem; font-weight: 400; opacity: 0.9; margin-top: 6px; color: #d8f3dc; }

    .metric-box {
        background: white;
        border: 1px solid #e9ecef;
        border-radius: 14px;
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .metric-box .label { font-size: 0.8rem; color: #6c757d; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
    .metric-box .value { font-size: 1.9rem; font-weight: 800; color: #1b4332; margin-top: 4px; }

    [data-testid="stMetricValue"] { color: #1b4332; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #52796f; font-weight: 600; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f6f8f6 0%, #eef3ee 100%);
        border-right: 1px solid #dde5dd;
    }
    section[data-testid="stSidebar"] h3 { color: #1b4332; }

    div[role="radiogroup"] label {
        padding: 6px 10px;
        border-radius: 8px;
        transition: background 0.15s;
    }
    div[role="radiogroup"] label:hover { background: #e0ede2; }

    .card {
        background: white;
        border: 1px solid #e9ecef;
        border-radius: 14px;
        padding: 1.4rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        margin-bottom: 1rem;
    }
    .card h4 { margin-top: 0; color: #1b4332; }

    hr { border-color: #e9ecef; margin: 1.4rem 0; }

    .stDataFrame { border-radius: 10px; overflow: hidden; }
    </style>
""", unsafe_allow_html=True)

BASE = r"C:\Users\HP\Downloads\GIS crop Maping Project\Output"

@st.cache_data
def load_data():
    return pd.read_csv(f"{BASE}/training_data_final.csv")

@st.cache_resource
def load_model():
    model = joblib.load(f"{BASE}/xgb_model.pkl")
    le = joblib.load(f"{BASE}/label_encoder.pkl")
    test_set = joblib.load(f"{BASE}/test_set.pkl")
    return model, le, test_set

df_all = load_data()
model, le, test_set = load_model()
X_test, y_test = test_set['X_test'], test_set['y_test']

band_names = joblib.load(f"{BASE}/band_names.pkl")
crop_labels = df_all.groupby('class_id')['class_name'].first().sort_index().tolist()

y_test_enc = le.transform(y_test)
y_pred_enc = model.predict(X_test)
y_pred = le.inverse_transform(y_pred_enc)

CROP_EMOJI = {"Cotton": "\U0001F33F", "Soybean": "\U0001FAD8", "Orange": "\U0001F34A",
              "Wheat": "\U0001F33E", "Fallow": "\U0001F7E4", "Water": "\U0001F4A7"}
CROP_COLORS = {"Cotton": "#e07a3f", "Soybean": "#4c9a5b", "Orange": "#e8590c",
               "Wheat": "#e0b400", "Fallow": "#8c6d4f", "Water": "#2a7fba"}

st.sidebar.markdown("### \U0001F33E AgriVision AI")
st.sidebar.caption("Satellite-based crop intelligence")
st.sidebar.divider()

page = st.sidebar.radio("Navigate", [
    "\U0001F3E0 Overview", "\U0001F4CA Data Analysis", "\U0001F916 Model Results",
    "\U0001F50D Index Explorer", "\U0001F33F Crop Signatures"
])

st.sidebar.divider()
selected_classes = st.sidebar.multiselect(
    "Filter Crop Classes", options=df_all['class_name'].unique(), default=df_all['class_name'].unique()
)
df_filtered = df_all[df_all['class_name'].isin(selected_classes)]

if page == "\U0001F3E0 Overview":
    st.markdown(f"""
    <div class="hero">
        <p class="hero-title">\U0001F33E AI-Assisted Crop Type & Cropping Pattern Mapping</p>
        <p class="hero-subtitle">Multi-seasonal Sentinel-2 satellite imagery + machine learning for agricultural intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    acc = accuracy_score(y_test_enc, y_pred_enc)
    kappa = cohen_kappa_score(y_test_enc, y_pred_enc)

    metrics = [
        ("Training Samples", f"{len(df_all)}"),
        ("Crop Classes", f"{df_all['class_name'].nunique()}"),
        ("Features", f"{len(band_names)}"),
        ("Test Accuracy", f"{acc*100:.0f}%"),
        ("Kappa Coefficient", f"{kappa:.2f}"),
    ]
    cols = st.columns(5)
    for col, (label, value) in zip(cols, metrics):
        col.markdown(f"""
        <div class="metric-box">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Accuracy measured on a held-out test set never seen during training \u2014 not training accuracy.")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
        <div class="card">
            <h4>\U0001F4CC Project Details</h4>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        | Detail | Info |
        |---|---|
        | Domain | Remote Sensing \u00d7 Precision Agriculture |
        | Satellite | Sentinel-2 Surface Reflectance |
        | Seasons | Kharif, Rabi, Zaid |
        | Model | XGBoost (300 trees) |
        | Class balancing | SMOTE |
        | Test accuracy | {acc*100:.0f}% |
        """)
    with col2:
        st.markdown("""
        <div class="card">
            <h4>\U0001F33E Crop Classes</h4>
        </div>
        """, unsafe_allow_html=True)
        chip_cols = st.columns(2)
        for i, crop in enumerate(crop_labels):
            chip_cols[i % 2].markdown(
                f"<div style='background:{CROP_COLORS.get(crop,'#ddd')}22; border-left:4px solid {CROP_COLORS.get(crop,'#999')}; "
                f"padding:8px 12px; border-radius:8px; margin-bottom:8px; font-weight:600;'>"
                f"{CROP_EMOJI.get(crop,'')} {crop}</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div class="card">
        <h4>\U0001F3AF What this project does</h4>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    This project combines **satellite remote sensing** with **machine learning** to automatically identify crop types
    and cropping patterns across an agricultural region known for cotton, soybean, orange, and wheat cultivation.

    Ground-truth training points were collected and validated across three agricultural seasons \u2014 **Kharif**
    (monsoon), **Rabi** (winter), and **Zaid** (summer) \u2014 to capture how each crop's spectral signature changes
    through its growth cycle. Spectral bands and vegetation indices (NDVI, NDWI, EVI, SAVI) were combined with
    engineered seasonal-change features and used to train an XGBoost classifier, balanced with SMOTE.
    """)

    st.divider()
    st.markdown("""
    <div class="card">
        <h4>\U0001F6E4\uFE0F From Research to Farmer Impact</h4>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    This dashboard is currently built for **technical and analytical review**. Turning it into a genuinely
    **farmer-facing tool** would need field-level lookup, actionable insights (not raw metrics), local language
    support, a mobile-first interface, and delivery through agricultural extension services. This project
    focused on validating the harder, foundational piece: an accurate, evaluated classification pipeline.
    """)
elif page == "\U0001F4CA Data Analysis":
    st.markdown('<div class="card"><h4>\U0001F4CA Data Analysis</h4></div>', unsafe_allow_html=True)
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Sample Distribution**")
        count_df = df_filtered['class_name'].value_counts().reset_index()
        count_df.columns = ['Crop', 'Count']
        fig = px.bar(count_df, x='Crop', y='Count', color='Crop', text='Count',
                     color_discrete_map=CROP_COLORS)
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, plot_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Class Distribution**")
        fig2 = px.pie(count_df, names='Crop', values='Count', color='Crop',
                      color_discrete_map=CROP_COLORS, hole=0.45)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**Descriptive Statistics per Class**")
    selected_index = st.selectbox("Select feature", band_names)
    stats = df_filtered.groupby('class_name')[selected_index].agg(['mean','std','min','max']).round(4).reset_index()
    stats.columns = ['Class','Mean','Std Dev','Min','Max']
    st.dataframe(stats, use_container_width=True, hide_index=True)

elif page == "\U0001F916 Model Results":
    st.header("\U0001F916 XGBoost Classification Results")
    st.caption("All metrics below are computed on a held-out test set the model never saw during training.")
    st.divider()

    acc = accuracy_score(y_test_enc, y_pred_enc)
    kappa = cohen_kappa_score(y_test_enc, y_pred_enc)
    c1, c2, c3 = st.columns(3)
    c1.metric("Test Accuracy", f"{acc*100:.2f}%")
    c2.metric("Kappa Coefficient", f"{kappa:.4f}")
    c3.metric("Test Samples", len(y_test_enc))

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion Matrix (normalized)**")
        cm = confusion_matrix(y_test_enc, y_pred_enc, normalize='true')
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='.2f', cmap='Greens', xticklabels=crop_labels, yticklabels=crop_labels, ax=ax, cbar_kws={'label':'Proportion'})
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        plt.tight_layout()
        st.pyplot(fig)
    with col2:
        st.markdown("**Per-Class Performance**")
        cm_counts = confusion_matrix(y_test_enc, y_pred_enc)
        prod_acc = cm_counts.diagonal() / cm_counts.sum(axis=1)
        user_acc = cm_counts.diagonal() / cm_counts.sum(axis=0)
        f1 = 2*(prod_acc*user_acc)/(prod_acc+user_acc)
        acc_df = pd.DataFrame({
            'Class': crop_labels,
            "Recall %": (prod_acc*100).round(1),
            "Precision %": (user_acc*100).round(1),
            'F1-Score': f1.round(3)
        })
        st.dataframe(acc_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Feature Importance**")
    imp_df = pd.DataFrame({'Feature': band_names, 'Importance': model.feature_importances_}).sort_values('Importance', ascending=False).head(20)
    fig2 = px.bar(imp_df, x='Importance', y='Feature', orientation='h', color='Importance', color_continuous_scale='Greens')
    fig2.update_layout(yaxis={'categoryorder':'total ascending'}, plot_bgcolor='white')
    st.plotly_chart(fig2, use_container_width=True)

elif page == "\U0001F50D Index Explorer":
    st.header("\U0001F50D Index Explorer")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Distribution by Crop**")
        idx = st.selectbox("Select feature", band_names)
        fig = px.box(df_filtered, x='class_name', y=idx, color='class_name', color_discrete_map=CROP_COLORS)
        fig.update_layout(showlegend=False, plot_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Two-Feature Scatter**")
        x_idx = st.selectbox("X-axis", band_names, index=0)
        y_idx = st.selectbox("Y-axis", band_names, index=1)
        fig2 = px.scatter(df_filtered, x=x_idx, y=y_idx, color='class_name', color_discrete_map=CROP_COLORS, hover_data=['class_name'])
        fig2.update_layout(plot_bgcolor='white')
        st.plotly_chart(fig2, use_container_width=True)

elif page == "\U0001F33F Crop Signatures":
    st.header("\U0001F33F Seasonal Crop Signatures")
    st.divider()
    index_type = st.radio("Select index", ["NDVI", "NDWI", "EVI", "SAVI"], horizontal=True)
    seasons = ['K', 'R', 'Z']
    season_labels = ['Kharif', 'Rabi', 'Zaid']
    cols = [f'{index_type}_{s}' for s in seasons]

    fig = go.Figure()
    for crop in df_filtered['class_name'].unique():
        subset = df_filtered[df_filtered['class_name'] == crop]
        means = [subset[c].mean() for c in cols]
        stds = [subset[c].std() for c in cols]
        fig.add_trace(go.Scatter(x=season_labels, y=means, mode='lines+markers', name=crop,
                                  line=dict(width=3, color=CROP_COLORS.get(crop)), marker=dict(size=10),
                                  error_y=dict(type='data', array=stds, visible=True, color=CROP_COLORS.get(crop))))
    fig.update_layout(title=f'{index_type} Seasonal Signature by Crop', xaxis_title='Season', yaxis_title=f'Mean {index_type}',
                       legend_title='Crop Type', height=480, hovermode='x unified', plot_bgcolor='white')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Index Heatmap Across Seasons**")
    all_indices = ['NDVI','NDWI','EVI','SAVI']
    all_cols = [c for idx in all_indices for c in [f'{idx}_{s}' for s in seasons] if c in df_filtered.columns]
    heat_data = df_filtered.groupby('class_name')[all_cols].mean().round(3)
    fig2, ax = plt.subplots(figsize=(14, 4.5))
    sns.heatmap(heat_data, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax, linewidths=0.5)
    ax.set_title('Mean Index Values per Crop per Season')
    plt.tight_layout()
    st.pyplot(fig2)

st.divider()
st.caption("Vidarbha Crop Classification \u00b7 Sentinel-2 \u00b7 XGBoost \u00b7 SMOTE \u00b7 Built with Streamlit")
