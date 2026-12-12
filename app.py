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
u1_opt = model_config.get('pso_best_units1', 103)
u2_opt = model_config.get('pso_best_units2', 50)
lr_opt = model_config.get('pso_best_lr', 0.005984)

DEFAULT_METRICS = {
    'Model A': {'MAE': 3.4548, 'RMSE': 4.3999, 'R2': 0.9333, 'MAPE': 0.7609},
    'Model B': {'MAE': 3.6060, 'RMSE': 4.5372, 'R2': 0.9290, 'MAPE': 0.7962},
    'Model C': {'MAE': 3.3986, 'RMSE': 4.2839, 'R2': 0.9367, 'MAPE': 0.7480},
    'Model D': {'MAE': 3.4774, 'RMSE': 4.3972, 'R2': 0.9333, 'MAPE': 0.7662},
}

# Gabungkan otomatis dengan default agar aman jika model_config.pkl lama belum memuat key 'MAPE'
raw_metrics = model_config.get('metrics_comparison', DEFAULT_METRICS)
metrics_dict = {}
for k, v_def in DEFAULT_METRICS.items():
    m_item = raw_metrics.get(k, v_def)
    metrics_dict[k] = {
        'MAE':  m_item.get('MAE',  v_def['MAE']),
        'RMSE': m_item.get('RMSE', v_def['RMSE']),
        'R2':   m_item.get('R2',   v_def['R2']),
        'MAPE': m_item.get('MAPE', v_def['MAPE']),
    }

# Cari model terbaik secara otomatis berdasarkan R2 tertinggi
best_model_key = max(metrics_dict, key=lambda k: metrics_dict[k]['R2'])
best_r2_val = metrics_dict[best_model_key]['R2']
best_mae_val = metrics_dict[best_model_key]['MAE']
best_mape_val = metrics_dict[best_model_key]['MAPE']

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
- **Best Test MAPE ({best_model_key}):** `{best_mape_val:.2f}%`
- **Decision Layer:** `Mamdani Fuzzy (4 Status)`
""")

# ==========================================
# MENU 1: OVERVIEW
# ==========================================
if menu == "1. Overview":
    st.title("⚡ Combined Cycle Power Plant Output Prediction")
    st.subheader("Sistem AI Hibrida: GA – PSO – MLP – Fuzzy Logic")

    st.markdown("""
    Dashboard ini memprediksi **daya listrik bersih (Megawatt / MW)** yang dihasilkan oleh Pembangkit Listrik Tenaga Gas dan Uap (*Combined Cycle Power Plant*) berdasarkan kondisi cuaca dan sensor turbin.
    """)

    # Ringkasan KPI Utama
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data Sensor", "9.568 Baris", "0 Missing Value", help="Dataset resmi UCI Machine Learning Repository (ID: 294).")
    k2.metric("Sensor Aktif (GA)", f"{len(selected_idx)} dari 4", f"{', '.join(selected_names)}", help="Sensor paling berpengaruh hasil seleksi Genetic Algorithm.")
    k3.metric(f"Akurasi Pola ({best_model_key})", f"{best_r2_val * 100:.2f}%", f"R² = {best_r2_val:.4f}", help="Seberapa baik AI menangkap pola naik-turunnya daya pembangkit.")
    k4.metric(f"Rata-rata Error ({best_model_key})", f"±{best_mae_val:.2f} MW", f"MAPE {best_mape_val:.2f}%", delta_color="inverse", help="Mean Absolute Error (MW) dan MAPE (persentase kesalahan rata-rata) pada data uji.")

    st.markdown("---")
    st.markdown("### 🧩 Cara Kerja 4 Metode")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.info("**1. 🧬 GA (Penyaring)**\n\nMemilih sensor yang paling penting dan membuang sensor yang kurang berpengaruh.")
    with c2:
        st.info("**2. 🐝 PSO (Penyetel)**\n\nMencari setelan otak AI terbaik (jumlah neuron & kecepatan belajar) secara otomatis.")
    with c3:
        st.info("**3. 🧠 MLP (Peramal)**\n\nJaringan saraf tiruan yang menghitung perkiraan angka daya listrik (MW).")
    with c4:
        st.info("**4. 🚦 Fuzzy (Penerjemah)**\n\nMengubah angka MW menjadi label status mudah dipahami (*Low – Optimal*).")

    st.markdown("---")
    st.markdown("""
    **Identitas Proyek:**
    * **Mata Kuliah**: Kecerdasan Buatan (TE2514031) – Kelas A
    * **Kelompok A3**: Rizky Jems G. S., Muhammad Mulia Haziq, I Made Ari Anggara, M. Raihan
    * **Dataset**: Combined Cycle Power Plant (UCI ID: 294)
    * **Alur Produksi Web**: `Dataset UCI` ➔ `MinMaxScaler` ➔ `GA (Feature Selection)` ➔ `PSO (Hyperparameter Tuning)` ➔ `MLP Regression` ➔ `Mamdani Fuzzy` ➔ `Streamlit`
    """)

# ==========================================
# MENU 2: DATASET EXPLORER
# ==========================================
elif menu == "2. Dataset Explorer":
    st.title("📊 Dataset Explorer (UCI CCPP ID: 294)")
    st.caption("Mengenal 4 sensor lingkungan (input) dan daya listrik bersih yang dihasilkan (target PE).")

    try:
        df = load_dataset()

        # Kamus Kolom Ramah Awam
        st.markdown("### 🏷️ Arti Setiap Kolom Sensor")
        cols_info = st.columns(5)
        cols_info[0].markdown("**🌡️ AT**\n\nSuhu Udara (°C)")
        cols_info[1].markdown("**💨 V**\n\nVakum Turbin (cm Hg)")
        cols_info[2].markdown("**🧭 AP**\n\nTekanan Udara (hPa)")
        cols_info[3].markdown("**💧 RH**\n\nKelembapan (%)")
        cols_info[4].markdown("**⚡ PE (Target)**\n\nDaya Listrik (MW)")

        st.markdown("---")
        c1, c2 = st.columns(2)

        # Grafik 1: Hubungan Suhu vs Daya Listrik
        with c1:
            st.markdown("**Pengaruh Suhu Udara (AT) terhadap Daya Listrik (PE)**")
            sample_df = df.sample(min(1000, len(df)), random_state=42)
            fig_scatter = px.scatter(
                sample_df, x="AT", y="PE",
                color="PE", color_continuous_scale="Turbo",
                labels={"AT": "Suhu Udara (°C)", "PE": "Daya Listrik (MW)"},
                opacity=0.65
            )
            fig_scatter.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.caption("💡 **Cara baca:** Makin dingin suhu udara (ke kiri), daya listrik makin tinggi (naik ke atas).")

        # Grafik 2: Heatmap Korelasi
        with c2:
            st.markdown("**Tingkat Hubungan Antar Variabel (Korelasi)**")
            corr = df.corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1
            )
            fig_corr.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_corr, use_container_width=True)
            st.caption("💡 **Cara baca:** Nilai mendekati `-1` (biru tua) atau `+1` (merah tua) artinya hubungannya sangat kuat.")

        with st.expander("🔍 Lihat Tabel Data Mentah, Statistik Deskriptif & Cek Missing Value"):
            st.write("**Cuplikan 10 Baris Pertama:**")
            st.dataframe(df.head(10), use_container_width=True)
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.write("**Statistik Deskriptif:**")
                st.dataframe(df.describe().T.style.format("{:.2f}"), use_container_width=True)
            with col_b:
                st.write("**Cek Data Kosong (Missing Values):**")
                st.dataframe(df.isnull().sum().rename("Jumlah Kosong"), use_container_width=True)
    except FileNotFoundError:
        st.error("File `Folds5x2_pp.xlsx` tidak ditemukan di direktori repositori.")

# ==========================================
# MENU 3: GA OPTIMIZATION
# ==========================================
elif menu == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (Seleksi Sensor Otomatis)")
    st.caption("Meniru proses seleksi alam (seleksi, pindah silang, mutasi) untuk memilih kombinasi sensor paling efektif.")

    # Status Visual 4 Sensor
    st.markdown("### Hasil Seleksi Sensor")
    scols = st.columns(4)
    for idx, feat in enumerate(ALL_FEATURES):
        is_selected = feat in selected_names
        nama, satuan, ket = FEATURE_DESC[feat]
        with scols[idx]:
            if is_selected:
                st.success(f"**✅ {feat} — DIPAKAI**\n\n{nama} ({satuan})")
            else:
                st.error(f"**❌ {feat} — DIELIMINASI**\n\n{nama} ({satuan})")

    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.metric("Kromosom Biner Terbaik", str(best_chrom), help="1 = sensor dipakai, 0 = sensor dibuang.")
    c2.metric("Jumlah Fitur Terpilih", f"{len(selected_names)} dari 4 Sensor", f"{', '.join(selected_names)}")

    if eliminated_names:
        st.info(
            f"💡 **Penjelasan Singkat:** GA mengeliminasi fitur **`{', '.join(eliminated_names)}`** karena kontribusinya "
            "paling rendah dibanding sensor lain dalam menurunkan error prediksi, sehingga sistem bisa bekerja dengan jumlah sensor lebih hemat."
        )
    else:
        st.info("💡 **Penjelasan Singkat:** GA mempertahankan seluruh 4 sensor karena kombinasi lengkap memberikan error validasi paling kecil.")

    with st.expander("🔍 Detail Parameter GA di Google Colab"):
        st.markdown("""
        - **Ukuran Populasi:** `8 kromosom` biner (panjang 4 bit mewakili `[AT, V, AP, RH]`)
        - **Jumlah Generasi:** `10 generasi` dengan mekanisme *Elitism*
        - **Operator Evolusi:** Seleksi *Roulette Wheel*, *One-Point Crossover* (`0.8`), *Bit-Flip Mutation* (`0.2`)
        - **Evaluasi Fitness:** MLP cepat 25 epoch pada *Validation Set* dengan rumus $\\text{Fitness} = \\frac{1}{1 + \\text{MSE}}$
        """)

# ==========================================
# MENU 4: PSO OPTIMIZATION
# ==========================================
elif menu == "4. PSO Optimization":
    st.title("🐝 Particle Swarm Optimization (Tuning Hyperparameter)")
    st.caption("Meniru kawanan burung mencari sumber makanan terbaik untuk menemukan setelan otak AI (MLP) paling pas tanpa tebak manual.")

    st.markdown("### Setelan Optimal Hasil Pencarian PSO (Model D)")
    p1, p2, p3 = st.columns(3)
    p1.metric(
        "Hidden Units Layer 1", f"{u1_opt} Neuron", "Rentang cari: 16 – 128",
        help="Jumlah sel saraf pada lapisan tersembunyi pertama."
    )
    p2.metric(
        "Hidden Units Layer 2", f"{u2_opt} Neuron", "Rentang cari: 8 – 64",
        help="Jumlah sel saraf pada lapisan tersembunyi kedua."
    )
    p3.metric(
        "Learning Rate (Adam)", f"{lr_opt:.6f}", "Rentang cari: 0.0005 – 0.01",
        help="Kecepatan belajar AI saat memperbaiki kesalahannya tiap iterasi."
    )

    st.success(
        "💡 **Kenapa perlu PSO?** Jika jumlah neuron atau *learning rate* salah tebak, AI bisa terlalu kaku (*underfitting*) "
        "atau sekadar menghafal data (*overfitting*). PSO menggerakkan kawanan partikel secara otomatis menuju kombinasi setelan dengan error validasi paling kecil."
    )

    with st.expander("🔍 Detail Teknis & Rumus Pembaruan Partikel PSO"):
        st.markdown("""
        - **Jumlah Partikel & Iterasi:** `8 partikel` selama `10 iterasi` (ruang pencarian 3 dimensi: `[units1, units2, lr]`)
        - **Koefisien Gerak:** Inersia `w = 0.5`, Kognitif (`pBest`) `c1 = 1.5`, Sosial (`gBest`) `c2 = 1.5`
        - **Fungsi Objektif (Validation Set):** $\\text{Fitness} = \\frac{1}{1 + \\text{MSE}}$
        """)
        st.latex(r"v_i^{t+1} = w \cdot v_i^t + c_1 \cdot r_1 \cdot (pBest_i - x_i^t) + c_2 \cdot r_2 \cdot (gBest - x_i^t)")
        st.latex(r"x_i^{t+1} = \text{clip}(x_i^t + v_i^{t+1},\; \text{bounds}_{\min},\; \text{bounds}_{\max})")

# ==========================================
# MENU 5: NEURAL NETWORK
# ==========================================
elif menu == "5. Neural Network":
    st.title("🧠 Neural Network (MLP Regression)")
    st.caption("Otak pemrediksi yang mempelajari pola non-linear antara sensor lingkungan dan daya listrik (MW).")

    # Visualisasi Struktur Layer MLP
    layers_df = pd.DataFrame({
        "Lapisan (Layer)": [
            f"Input Layer\n({', '.join(selected_names)})",
            "Hidden Layer 1\n(Aktivasi: ReLU)",
            "Hidden Layer 2\n(Aktivasi: ReLU)",
            "Output Layer\n(Aktivasi: Linear)"
        ],
        "Jumlah Neuron": [len(selected_idx), u1_opt, u2_opt, 1],
        "Warna": ["#38BDF8", "#818CF8", "#6366F1", "#10B981"]
    })

    fig_nn = go.Figure(data=[
        go.Bar(
            x=layers_df["Lapisan (Layer)"],
            y=layers_df["Jumlah Neuron"],
            marker_color=layers_df["Warna"],
            text=[f"{n} unit" for n in layers_df["Jumlah Neuron"]],
            textposition="outside"
        )
    ])
    fig_nn.update_layout(
        title="Arsitektur Jaringan Saraf Aktif (Model D)",
        yaxis_title="Jumlah Unit / Neuron",
        yaxis=dict(range=[0, max(u1_opt, u2_opt) * 1.25]),
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_nn, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        **Konfigurasi Arsitektur:**
        * **Input Layer**: `{len(selected_idx)}` unit sensor terpilih GA (`{', '.join(selected_names)}`)
        * **Hidden Layer 1**: `{u1_opt}` neuron (Aktivasi `ReLU`)
        * **Hidden Layer 2**: `{u2_opt}` neuron (Aktivasi `ReLU`)
        * **Output Layer**: `1` neuron (Aktivasi `Linear` untuk angka kontinu MW)
        """)
    with c2:
        st.markdown(f"""
        **Konfigurasi Pelatihan:**
        * **Optimizer**: Adam (`learning_rate = {lr_opt:.6f}`)
        * **Loss Function**: Mean Squared Error (`MSE`)
        * **Proteksi Overfitting**: `EarlyStopping` pada *Validation Loss*
        * **Normalisasi Input**: `MinMaxScaler` (skala `0 – 1`)
        """)

# ==========================================
# MENU 6: FUZZY INFERENCE
# ==========================================
elif menu == "6. Fuzzy Inference":
    st.title("🚦 Fuzzy Logic Decision-Support Layer (Mamdani)")
    st.caption("Menerjemahkan angka daya listrik (MW) menjadi kategori performa operasional yang mudah dipahami operator.")

    # Plot Interaktif Input & Output Membership Functions
    f1, f2 = st.columns(2)

    with f1:
        st.markdown("**1. Fungsi Keanggotaan Input — Prediksi Daya (PE)**")
        x_pe = np.arange(420, 496.5, 0.5)
        fig_in = go.Figure()
        fig_in.add_trace(go.Scatter(x=x_pe, y=fuzz.trapmf(x_pe, [420, 420, 432, 442]), name="Low", line=dict(color="#EF4444", width=2.5)))
        fig_in.add_trace(go.Scatter(x=x_pe, y=fuzz.trimf(x_pe, [438, 450, 460]), name="Normal", line=dict(color="#F59E0B", width=2.5)))
        fig_in.add_trace(go.Scatter(x=x_pe, y=fuzz.trimf(x_pe, [455, 468, 478]), name="Good", line=dict(color="#3B82F6", width=2.5)))
        fig_in.add_trace(go.Scatter(x=x_pe, y=fuzz.trapmf(x_pe, [472, 482, 496, 496]), name="Optimal", line=dict(color="#10B981", width=2.5)))
        fig_in.update_layout(
            xaxis_title="Prediksi Daya Listrik (MW)",
            yaxis_title="Derajat Keanggotaan (0 – 1)",
            height=340, margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_in, use_container_width=True)

    with f2:
        st.markdown("**2. Fungsi Keanggotaan Output — Skor Performa (0–100)**")
        x_st = np.arange(0, 101, 1)
        fig_out = go.Figure()
        fig_out.add_trace(go.Scatter(x=x_st, y=fuzz.trimf(x_st, [0, 0, 35]), name="Low", line=dict(color="#EF4444", width=2.5)))
        fig_out.add_trace(go.Scatter(x=x_st, y=fuzz.trimf(x_st, [25, 50, 70]), name="Normal", line=dict(color="#F59E0B", width=2.5)))
        fig_out.add_trace(go.Scatter(x=x_st, y=fuzz.trimf(x_st, [60, 75, 88]), name="Good", line=dict(color="#3B82F6", width=2.5)))
        fig_out.add_trace(go.Scatter(x=x_st, y=fuzz.trimf(x_st, [80, 100, 100]), name="Optimal", line=dict(color="#10B981", width=2.5)))
        fig_out.update_layout(
            xaxis_title="Skor Indeks Operasi (0 – 100)",
            yaxis_title="Derajat Keanggotaan (0 – 1)",
            height=340, margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_out, use_container_width=True)

    st.info(
        "💡 **Cara membaca sumbu kiri (0.0 – 1.0):** Itu adalah **Derajat Keanggotaan** (bukan probabilitas). "
        "Nilai `1.0` berarti daya listrik mutlak masuk kategori tersebut, `0.0` berarti tidak masuk, dan kurva yang saling bersilangan membuat perpindahan status terasa halus."
    )

    st.markdown("### 📜 Basis Aturan IF-THEN (Mamdani Centroid)")
    rules_df = pd.DataFrame([
        {"Rule": "Rule 1", "Kondisi Input (IF PE)": "Low (420 – 442 MW)",     "Keputusan (THEN Status)": "🔴 Low (Skor < 35)",        "Makna bagi Operator": "Output rendah, cek efisiensi pendinginan/beban."},
        {"Rule": "Rule 2", "Kondisi Input (IF PE)": "Normal (438 – 460 MW)",  "Keputusan (THEN Status)": "🟡 Normal (Skor 35 – 64)",  "Makna bagi Operator": "Operasi standar sesuai rata-rata harian (~454 MW)."},
        {"Rule": "Rule 3", "Kondisi Input (IF PE)": "Good (455 – 478 MW)",    "Keputusan (THEN Status)": "🔵 Good (Skor 65 – 81)",    "Makna bagi Operator": "Performa bagus, daya di atas rata-rata."},
        {"Rule": "Rule 4", "Kondisi Input (IF PE)": "Optimal (472 – 496 MW)", "Keputusan (THEN Status)": "🟢 Optimal (Skor ≥ 82)",    "Makna bagi Operator": "Performa puncak dengan efisiensi daya terbaik."},
    ])
    st.dataframe(rules_df, use_container_width=True, hide_index=True)

# ==========================================
# MENU 7: PREDICTION & SIMULATION (RAMAH AWAM)
# ==========================================
elif menu == "7. Prediction & Simulation":
    st.title("🔮 Prediksi Daya & Simulasi Real-Time")
    st.caption("Geser slider sensor atau pilih tombol skenario cepat di bawah—hasil perkiraan listrik dan status performa langsung muncul otomatis.")

    # Inisialisasi state slider agar tombol preset langsung bekerja 1x klik
    if "at_slider" not in st.session_state:
        st.session_state.at_slider = 15.0
        st.session_state.v_slider = 40.0
        st.session_state.ap_slider = 1013.0
        st.session_state.rh_slider = 75.0

    def set_preset(at, v, ap, rh):
        st.session_state.at_slider = at
        st.session_state.v_slider = v
        st.session_state.ap_slider = ap
        st.session_state.rh_slider = rh

    # Tombol Skenario Cepat
    st.markdown("**Pilih Skenario Cepat (Untuk Simulasi Instan):**")
    b1, b2, b3 = st.columns(3)
    b1.button("❄️ Cuaca Sejuk (Performa Optimal)", on_click=set_preset, args=(8.0, 38.0, 1018.0, 70.0), use_container_width=True)
    b2.button("🌤️ Kondisi Harian Normal", on_click=set_preset, args=(20.0, 54.0, 1013.0, 73.0), use_container_width=True)
    b3.button("🔥 Cuaca Panas Terik (Daya Turun)", on_click=set_preset, args=(33.0, 73.0, 1005.0, 55.0), use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        at_val = st.slider(
            "🌡️ Suhu Udara Sekitar (AT) [°C]", min_value=1.8, max_value=37.1, step=0.1, key="at_slider",
            help=FEATURE_DESC['AT'][2]
        )
        v_val = st.slider(
            "💨 Tekanan Vakum Turbin (V) [cm Hg]", min_value=25.3, max_value=81.6, step=0.1, key="v_slider",
            help=FEATURE_DESC['V'][2]
        )
    with c2:
        ap_val = st.slider(
            "🧭 Tekanan Udara (AP) [hPa]", min_value=992.9, max_value=1033.3, step=0.1, key="ap_slider",
            help=FEATURE_DESC['AP'][2]
        )
        rh_val = st.slider(
            "💧 Kelembapan Udara (RH) [%]", min_value=25.5, max_value=100.0, step=0.1, key="rh_slider",
            help=FEATURE_DESC['RH'][2]
        )

    # Eksekusi Prediksi Real-Time (Sangat cepat dengan direct tensor call)
    raw_input = np.array([[at_val, v_val, ap_val, rh_val]], dtype=np.float32)
    scaled_input = scaler_X.transform(raw_input)
    ga_input = scaled_input[:, selected_idx].astype(np.float32)

    pred_pe = float(model_D(ga_input, training=False).numpy()[0][0])
    fuzzy_score, fuzzy_decision = get_fuzzy_decision(pred_pe)

    st.markdown("---")
    st.markdown("### 📊 Hasil Prediksi & Evaluasi Operasional")

    # Dua Grafik Speedometer (Gauge) Berdampingan
    g1, g2 = st.columns(2)
    with g1:
        fig_pe = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred_pe,
            number={"suffix": " MW", "valueformat": ".2f"},
            title={"text": "Perkiraan Daya Listrik Bersih (PE)"},
            gauge={
                "axis": {"range": [420, 496]},
                "bar": {"color": "#2563EB"},
                "steps": [
                    {"range": [420, 440], "color": "#FEE2E2"},
                    {"range": [440, 458], "color": "#FEF3C7"},
                    {"range": [458, 475], "color": "#DBEAFE"},
                    {"range": [475, 496], "color": "#D1FAE5"},
                ],
            }
        ))
        fig_pe.update_layout(height=290, margin=dict(l=20, r=20, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pe, use_container_width=True)

    with g2:
        bar_color = {"Optimal": "#10B981", "Good": "#3B82F6", "Normal": "#F59E0B", "Low": "#EF4444"}[fuzzy_decision]
        fig_fz = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fuzzy_score,
            number={"suffix": " / 100", "valueformat": ".1f"},
            title={"text": f"Status Operasi Fuzzy: {fuzzy_decision}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 35], "color": "#FEE2E2"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 82], "color": "#DBEAFE"},
                    {"range": [82, 100], "color": "#D1FAE5"},
                ],
            }
        ))
        fig_fz.update_layout(height=290, margin=dict(l=20, r=20, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_fz, use_container_width=True)

    # Kotak Rekomendasi Bahasa Manusia
    rekomendasi = {
        "Optimal": ("success", "🟢 **Performa Puncak (Optimal)!** Kondisi lingkungan sangat mendukung—pembangkit menghasilkan daya listrik mendekati kapasitas maksimal."),
        "Good":    ("info",    "🔵 **Performa Bagus (Good).** Output daya berada di atas rata-rata operasi harian (~454 MW)."),
        "Normal":  ("warning", "🟡 **Performa Standar (Normal).** Pembangkit beroperasi stabil di kisaran rata-rata produksi harian."),
        "Low":     ("error",   "🔴 **Performa Rendah (Low).** Suhu lingkungan atau tekanan vakum tinggi menurunkan produksi listrik; disarankan memantau efisiensi pendinginan.")
    }
    box_type, box_msg = rekomendasi[fuzzy_decision]
    getattr(st, box_type)(box_msg)

    with st.expander("🔍 Lihat Proses Perhitungan di Balik Layar"):
        st.write(f"- **Input Mentah (4 Sensor):** `AT={at_val:.1f}, V={v_val:.1f}, AP={ap_val:.1f}, RH={rh_val:.1f}`")
        st.write(f"- **Fitur Lolos GA ({len(selected_idx)} Sensor):** `{selected_names}` ➔ Nilai ternormalisasi (0–1): `{np.round(ga_input[0], 4).tolist()}`")
        st.write(f"- **Output Regresi MLP (Model D):** `{pred_pe:.4f} MW`")
        st.write(f"- **Output Mamdani Fuzzy (Centroid):** Skor `{fuzzy_score:.2f} / 100` ➔ Kategori **`{fuzzy_decision}`**")

# ==========================================
# MENU 8: MODEL COMPARISON (QUANTITATIVE + PLOTLY)
# ==========================================
elif menu == "8. Model Comparison":
    st.title("📈 Model Comparison (Ablation Study A–E)")

    n_ga = len(selected_idx)
    df_comp = pd.DataFrame([
        {
            "Model": "A: Baseline MLP", "n_features": 4,
            "MAE (MW)": metrics_dict['Model A']['MAE'],
            "RMSE (MW)": metrics_dict['Model A']['RMSE'],
            "R² Score": metrics_dict['Model A']['R2'],
            "MAPE (%)": metrics_dict['Model A']['MAPE'],
        },
        {
            "Model": "B: GA + MLP", "n_features": n_ga,
            "MAE (MW)": metrics_dict['Model B']['MAE'],
            "RMSE (MW)": metrics_dict['Model B']['RMSE'],
            "R² Score": metrics_dict['Model B']['R2'],
            "MAPE (%)": metrics_dict['Model B']['MAPE'],
        },
        {
            "Model": "C: PSO + MLP", "n_features": 4,
            "MAE (MW)": metrics_dict['Model C']['MAE'],
            "RMSE (MW)": metrics_dict['Model C']['RMSE'],
            "R² Score": metrics_dict['Model C']['R2'],
            "MAPE (%)": metrics_dict['Model C']['MAPE'],
        },
        {
            "Model": "D: GA + PSO + MLP", "n_features": n_ga,
            "MAE (MW)": metrics_dict['Model D']['MAE'],
            "RMSE (MW)": metrics_dict['Model D']['RMSE'],
            "R² Score": metrics_dict['Model D']['R2'],
            "MAPE (%)": metrics_dict['Model D']['MAPE'],
        },
        {
            "Model": "Dummy (Mean PE)", "n_features": 0,
            "MAE (MW)": 14.8500,
            "RMSE (MW)": 17.0670,
            "R² Score": 0.0000,
            "MAPE (%)": 3.2700,
        },
    ])

    st.subheader("1. Quantitative Comparison Table (Models A–D vs. Dummy Baseline)")
    st.dataframe(
        df_comp.style.format({
            "MAE (MW)": "{:.4f}",
            "RMSE (MW)": "{:.4f}",
            "R² Score": "{:.4f}",
            "MAPE (%)": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Empat Diagram Batang 2x2 (R², MAE, MAPE, RMSE)
    df_plot = df_comp.iloc[:4]
    bar_colors = ["#8FA3B0", "#38BDF8", "#818CF8", "#10B981"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Test R² Comparison (Higher is Better)**")
        fig_r2 = go.Figure(data=[
            go.Bar(
                x=df_plot["Model"],
                y=df_plot["R² Score"],
                marker_color=bar_colors,
                text=[f"{v:.4f}" for v in df_plot["R² Score"]],
                textposition="outside",
            )
        ])
        fig_r2.add_hline(
            y=0.90,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text="Target R² (0.9000)",
            annotation_position="bottom right",
            annotation_font_color="#EF4444"
        )
        fig_r2.update_layout(
            yaxis_title="R² Score",
            yaxis=dict(range=[0, 1.08]),
            height=350,
            margin=dict(l=20, r=20, t=30, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    with col2:
        st.markdown("**Test Prediction MAE (Lower is Better)**")
        fig_mae = go.Figure(data=[
            go.Bar(
                x=df_plot["Model"],
                y=df_plot["MAE (MW)"],
                marker_color=bar_colors,
                text=[f"{v:.4f}" for v in df_plot["MAE (MW)"]],
                textposition="outside",
            )
        ])
        fig_mae.update_layout(
            yaxis_title="MAE (MW)",
            yaxis=dict(range=[0, max(df_plot["MAE (MW)"]) * 1.25]),
            height=350,
            margin=dict(l=20, r=20, t=30, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_mae, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Test Prediction MAPE (%) (Lower is Better)**")
        fig_mape = go.Figure(data=[
            go.Bar(
                x=df_plot["Model"],
                y=df_plot["MAPE (%)"],
                marker_color=bar_colors,
                text=[f"{v:.2f}%" for v in df_plot["MAPE (%)"]],
                textposition="outside",
            )
        ])
        fig_mape.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="#10B981",
            annotation_text="Batas Sangat Akurat (< 1.00%)",
            annotation_position="top right",
            annotation_font_color="#10B981"
        )
        fig_mape.update_layout(
            yaxis_title="MAPE (%)",
            yaxis=dict(range=[0, max(1.15, max(df_plot["MAPE (%)"]) * 1.35)]),
            height=350,
            margin=dict(l=20, r=20, t=30, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_mape, use_container_width=True)

    with col4:
        st.markdown("**Test Prediction RMSE (Lower is Better)**")
        fig_rmse = go.Figure(data=[
            go.Bar(
                x=df_plot["Model"],
                y=df_plot["RMSE (MW)"],
                marker_color=bar_colors,
                text=[f"{v:.4f}" for v in df_plot["RMSE (MW)"]],
                textposition="outside",
            )
        ])
        fig_rmse.update_layout(
            yaxis_title="RMSE (MW)",
            yaxis=dict(range=[0, max(df_plot["RMSE (MW)"]) * 1.25]),
            height=350,
            margin=dict(l=20, r=20, t=30, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_rmse, use_container_width=True)

    # Kotak Kesimpulan Sederhana (Otomatis menyesuaikan hasil artefak)
    st.success(
        f"🏆 **Kesimpulan Sederhana:** Dari keempat skenario eksperimen di data uji, **{best_model_key}** memberikan "
        f"performa paling akurat dengan tingkat kecocokan pola **{best_r2_val * 100:.2f}%**, rata-rata kesalahan hanya "
        f"**±{best_mae_val:.2f} MW**, dan persentase error **MAPE {best_mape_val:.2f}%** (< 1%, jauh mengungguli *Dummy Baseline* yang meleset ±14,85 MW)."
    )

    with st.expander("📖 Bingung arti R², MAE, RMSE, MAPE, dan Dummy Baseline? Klik di sini"):
        st.markdown(f"""
        - **R² Score (Makin tinggi makin bagus):** Bayangkan seperti nilai ujian dalam persen. Angka `{best_r2_val:.4f}` artinya AI berhasil memahami **{best_r2_val * 100:.2f}%** pola naik-turunnya daya listrik secara tepat.
        - **MAE / Rata-rata Kesalahan (Makin rendah makin bagus):** Rata-rata melesetnya tebakan AI dalam satuan Megawatt (MW). Jika MAE = `{best_mae_val:.2f} MW`, artinya saat daya asli `450 MW`, tebakan AI rata-rata di kisaran `{450 - best_mae_val:.1f} – {450 + best_mae_val:.1f} MW`.
        - **RMSE (Makin rendah makin bagus):** Mirip seperti MAE, tetapi memberi hukuman lebih berat pada kesalahan tebakan yang meleset jauh.
        - **MAPE / Persentase Kesalahan (Makin rendah makin bagus):** Rata-rata persentase melesetnya prediksi dibanding daya asli. Nilai `{best_mape_val:.2f}%` artinya tebakan rata-rata hanya meleset kurang dari 1% dari kapasitas pembangkit.
        - **Dummy Baseline:** Tebakan "asal pukul rata" memakai nilai rata-rata daya listrik (~454,36 MW) tanpa AI (`MAE ±14,85 MW`, `MAPE ~3,27%`), dipakai untuk membuktikan model AI kita jauh lebih akurat.
        """)
