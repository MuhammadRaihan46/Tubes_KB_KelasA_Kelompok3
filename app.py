import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from tensorflow.keras.models import load_model
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(
    page_title="CCPP Hybrid Intelligent System",
    page_icon="⚡",
    layout="wide"
)

# ==========================================
# 1. LOAD ARTEFAK MODEL & DATASET (CACHED)
# ==========================================
@st.cache_resource
def load_artifacts():
    scaler = joblib.load('scaler_X.pkl')
    config = joblib.load('model_config.pkl')
    model = load_model('model_D_pe.keras')
    return scaler, config, model

@st.cache_data
def load_dataset():
    return pd.read_excel('Folds5x2_pp.xlsx', sheet_name=0)

scaler_X, model_config, model_D = load_artifacts()

# Ekstrak metadata dinamis dari model_config.pkl
ALL_FEATURES = ['AT', 'V', 'AP', 'RH']
FEATURE_DESC = {
    'AT': ('Suhu Udara Sekitar', '°C', 'Suhu lingkungan; makin rendah suhu, udara makin rapat sehingga daya turbin meningkat.'),
    'V':  ('Tekanan Vakum Turbin', 'cm Hg', 'Tekanan vakum pembuangan turbin uap; nilai lebih rendah umumnya menaikkan output daya.'),
    'AP': ('Tekanan Udara', 'hPa', 'Tekanan atmosfer di area pembangkit listrik.'),
    'RH': ('Kelembapan Udara', '%', 'Persentase kadar uap air di udara sekitar pembangkit.')
}

selected_idx = model_config.get('selected_features_idx', [0, 1, 3])
selected_names = model_config.get('selected_feature_names', [ALL_FEATURES[i] for i in selected_idx])
eliminated_names = [f for f in ALL_FEATURES if f not in selected_names]
best_chrom = model_config.get('best_chromosome', [1 if f in selected_names else 0 for f in ALL_FEATURES])
u1_opt = model_config.get('pso_best_units1', 57)
u2_opt = model_config.get('pso_best_units2', 56)
lr_opt = model_config.get('pso_best_lr', 0.008934)
metrics_dict = model_config.get('metrics_comparison', {
    'Model A': {'MAE': 3.4657, 'RMSE': 4.3836, 'R2': 0.9338},
    'Model B': {'MAE': 3.4805, 'RMSE': 4.4116, 'R2': 0.9329},
    'Model C': {'MAE': 3.3755, 'RMSE': 4.2390, 'R2': 0.9381},
    'Model D': {'MAE': 3.6152, 'RMSE': 4.5308, 'R2': 0.9292},
})

# Cari model terbaik secara otomatis berdasarkan R2 tertinggi
best_model_key = max(metrics_dict, key=lambda k: metrics_dict[k]['R2'])
best_r2_val = metrics_dict[best_model_key]['R2']
best_mae_val = metrics_dict[best_model_key]['MAE']

# ==========================================
# 2. SETUP FUZZY INFERENCE SYSTEM (MAMDANI)
# ==========================================
@st.cache_resource
def build_fuzzy_control_system():
    pe_input = ctrl.Antecedent(np.arange(420, 496.5, 0.5), 'pe_prediction')
    operating_status = ctrl.Consequent(np.arange(0, 101, 1), 'operating_status')

    pe_input['Low'] = fuzz.trapmf(pe_input.universe, [420, 420, 432, 442])
    pe_input['Normal'] = fuzz.trimf(pe_input.universe, [438, 450, 460])
    pe_input['Good'] = fuzz.trimf(pe_input.universe, [455, 468, 478])
    pe_input['Optimal'] = fuzz.trapmf(pe_input.universe, [472, 482, 496, 496])

    operating_status['Low'] = fuzz.trimf(operating_status.universe, [0, 0, 35])
    operating_status['Normal'] = fuzz.trimf(operating_status.universe, [25, 50, 70])
    operating_status['Good'] = fuzz.trimf(operating_status.universe, [60, 75, 88])
    operating_status['Optimal'] = fuzz.trimf(operating_status.universe, [80, 100, 100])

    rules = [
        ctrl.Rule(pe_input['Low'], operating_status['Low']),
        ctrl.Rule(pe_input['Normal'], operating_status['Normal']),
        ctrl.Rule(pe_input['Good'], operating_status['Good']),
        ctrl.Rule(pe_input['Optimal'], operating_status['Optimal']),
    ]
    return ctrl.ControlSystem(rules)

fuzzy_ctrl_system = build_fuzzy_control_system()

def get_fuzzy_decision(pe_val):
    sim = ctrl.ControlSystemSimulation(fuzzy_ctrl_system)
    pe_clipped = float(np.clip(pe_val, 420.0, 496.0))
    sim.input['pe_prediction'] = pe_clipped
    sim.compute()
    score = float(sim.output['operating_status'])

    if score < 35:
        category = "Low"
    elif score < 65:
        category = "Normal"
    elif score < 82:
        category = "Good"
    else:
        category = "Optimal"
    return score, category

# ==========================================
# SIDEBAR NAVIGASI + RINGKASAN KONFIGURASI
# ==========================================
st.sidebar.title("⚡ CCPP Intelligent System")
st.sidebar.caption("Kelompok A3 • Kelas A • TE2514031\nKecerdasan Buatan")

menu = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Dataset Explorer",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network",
        "6. Fuzzy Inference",
        "7. Prediction & Simulation",
        "8. Model Comparison"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Final Hybrid Configuration")
st.sidebar.markdown(f"""
- **Sensors (GA):** `{len(selected_idx)}/4` ({', '.join(selected_names)})
- **MLP Units (PSO):** `{u1_opt}` | `{u2_opt}`
- **Learning Rate:** `{lr_opt:.6f}`
- **Best Test R² ({best_model_key}):** `{best_r2_val * 100:.2f}%`
- **Best Test MAE ({best_model_key}):** `{best_mae_val:.4f} MW`
- **Decision Layer:** `Mamdani Fuzzy (4 Status)`
""")

# ==========================================
# MENU 1: OVERVIEW
# ==========================================
if menu == "1. Overview":
    st.title("⚡ Combined Cycle Power Plant Output Prediction")
    st.subheader("Sistem AI Hibrida: GA – PSO – MLP – Fuzzy Logic")

    st.markdown("""
    Dashboard ini memprediksi **daya listrik bersih (Megawatt / MW)** yang dihasilkan oleh Pembangkit Listrik Tenaga Gas dan Uap (*Combined Cycle Power Plant*) berdasarkan kondisi cuaca dan sensor turbin, lalu menerjemahkannya menjadi **status operasional** yang mudah dibaca operator.
    """)

    # Ringkasan KPI Utama
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data Sensor", "9.568 Baris", "0 Missing Value", help="Dataset resmi UCI Machine Learning Repository (ID: 294).")
    k2.metric("Sensor Aktif (GA)", f"{len(selected_idx)} dari 4", f"{', '.join(selected_names)}", help="Sensor paling berpengaruh hasil seleksi Genetic Algorithm.")
    k3.metric(f"Akurasi Pola ({best_model_key})", f"{best_r2_val * 100:.2f}%", f"R² = {best_r2_val:.4f}", help="Seberapa baik AI menangkap pola naik-turunnya daya pembangkit.")
    k4.metric(f"Rata-rata Error ({best_model_key})", f"±{best_mae_val:.2f} MW", "< 1% dari ~454 MW", delta_color="inverse", help="Mean Absolute Error pada data uji (Test Set).")

    st.markdown("---")
    st.markdown("### 🧩 Cara Kerja 4 Metode AI (Versi Singkat)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
