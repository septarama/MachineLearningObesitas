import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Klasifikasi Tingkat Obesitas",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "obesity_level_model.joblib"

# ============================================================
# STYLE
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: #f5f7fb;
    }
    [data-testid="stSidebar"] {
        background: #101b35;
    }
    [data-testid="stSidebar"] * {
        color: #eef3ff;
    }
    .sidebar-brand {
        padding: 10px 4px 22px 4px;
    }
    .sidebar-brand small {
        color: #9fb0d2;
        letter-spacing: 1.8px;
        font-weight: 700;
    }
    .sidebar-brand h2 {
        color: white;
        margin: 5px 0 2px 0;
        font-size: 24px;
    }
    .sidebar-brand p {
        color: #aebcda;
        font-size: 12px;
        margin: 0;
    }
    .hero {
        background: linear-gradient(120deg, #14264b 0%, #244d86 100%);
        padding: 30px 34px;
        border-radius: 20px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(24, 48, 89, .12);
    }
    .hero .eyebrow {
        color: #b9d3ff;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 11px;
        font-weight: 700;
    }
    .hero h1 {
        color: white;
        font-size: clamp(27px, 4vw, 39px);
        margin: 8px 0;
        font-weight: 800;
    }
    .hero p {
        color: #dce8fb;
        font-size: 14px;
        max-width: 760px;
        margin-bottom: 0;
        line-height: 1.7;
    }
    .section-title {
        color: #152342;
        font-size: 22px;
        font-weight: 750;
        margin: 8px 0 4px 0;
    }
    .section-subtitle {
        color: #68758d;
        font-size: 13px;
        margin-bottom: 18px;
    }
    .info-card {
        background: white;
        border: 1px solid #e7ebf3;
        border-radius: 16px;
        padding: 19px 20px;
        min-height: 116px;
        box-shadow: 0 4px 14px rgba(24, 48, 89, .035);
    }
    .info-card .label {
        color: #738099;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .info-card .value {
        color: #172747;
        font-size: 23px;
        font-weight: 800;
        line-height: 1.25;
        overflow-wrap: anywhere;
    }
    .info-card .hint {
        color: #8a95a8;
        font-size: 11px;
        margin-top: 6px;
    }
    .result-card {
        background: linear-gradient(135deg, #eaf2ff 0%, #f7faff 100%);
        border: 1px solid #cbdcf8;
        border-radius: 18px;
        padding: 24px;
        margin: 12px 0 18px 0;
    }
    .result-card .result-label {
        color: #55709b;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
    }
    .result-card .result-value {
        color: #173b70;
        font-size: clamp(23px, 3vw, 34px);
        font-weight: 800;
        margin-top: 8px;
    }
    .note {
        background: #fff8e8;
        border: 1px solid #f2dfad;
        color: #765719;
        border-radius: 12px;
        padding: 12px 15px;
        font-size: 12px;
        line-height: 1.6;
    }
    .footer {
        color: #8993a5;
        font-size: 11px;
        text-align: center;
        padding: 24px 0 10px 0;
    }
    div[data-testid="stForm"] {
        background: white;
        border: 1px solid #e7ebf3;
        padding: 20px;
        border-radius: 16px;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 44px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_artifact(path):
    return joblib.load(path)


if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model **{MODEL_PATH}** tidak ditemukan. "
        "Pastikan file model berada satu folder dengan app.py."
    )
    st.stop()

try:
    artifact = load_artifact(MODEL_PATH)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
except Exception as exc:
    st.error("Model gagal dimuat.")
    st.code(str(exc))
    st.info(
        "Pastikan versi scikit-learn pada requirements.txt sama dengan versi "
        "yang digunakan saat model disimpan (proyek ini menggunakan 1.6.1)."
    )
    st.stop()

# ============================================================
# KONFIGURASI INPUT
# ============================================================
NUMERIC_FIELDS = {
    "Age": {
        "label": "Usia (tahun)",
        "help": "Masukkan usia dalam tahun penuh.",
        "min": 1, "max": 100, "value": 25, "step": 1, "format": "%d",
    },
    "Height": {
        "label": "Tinggi badan (meter)",
        "help": "Masukkan tinggi badan dalam meter. Contoh: 1,70 m.",
        "min": 1.0, "max": 2.2, "value": 1.70, "step": 0.01, "format": "%.2f",
    },
    "Weight": {
        "label": "Berat badan (kilogram)",
        "help": "Masukkan berat badan dalam kilogram (kg).",
        "min": 25, "max": 250, "value": 70, "step": 1, "format": "%d",
    },
    "FCVC": {
        "label": "Frekuensi konsumsi sayuran",
        "help": "Pilih tingkat kebiasaan konsumsi sayuran sesuai skala dataset: 1 = jarang, 2 = kadang-kadang, 3 = selalu.",
        "options": {"Jarang": 1.0, "Kadang-kadang": 2.0, "Selalu": 3.0},
    },
    "NCP": {
        "label": "Jumlah makan utama per hari (kali)",
        "help": "Berapa kali makan utama dalam sehari. Masukkan jumlah kali, bukan jumlah camilan.",
        "min": 1, "max": 5, "value": 3, "step": 1, "format": "%d",
    },
    "CH2O": {
        "label": "Tingkat konsumsi air minum",
        "help": "Pilih tingkat konsumsi air berdasarkan skala pada dataset (1–3). Nilai ini bukan pengukuran liter yang presisi.",
        "options": {"Rendah (1)": 1.0, "Sedang (2)": 2.0, "Tinggi (3)": 3.0},
    },
    "FAF": {
        "label": "Frekuensi aktivitas fisik",
        "help": "Pilih tingkat aktivitas fisik berdasarkan skala numerik yang digunakan dalam dataset (0–3).",
        "options": {"Tidak pernah (0)": 0.0, "Rendah (1)": 1.0, "Sedang (2)": 2.0, "Tinggi (3)": 3.0},
    },
    "TUE": {
        "label": "Waktu penggunaan perangkat teknologi",
        "help": "Pilih tingkat penggunaan perangkat teknologi berdasarkan skala dataset (0–2), bukan jumlah jam yang terukur secara presisi.",
        "options": {"Rendah (0)": 0.0, "Sedang (1)": 1.0, "Tinggi (2)": 2.0},
    },
}

CATEGORICAL_FIELDS = {
    "Gender": {
        "label": "Jenis kelamin",
        "options": {"Perempuan": "Female", "Laki-laki": "Male"},
    },
    "family_history_with_overweight": {
        "label": "Riwayat keluarga dengan kelebihan berat badan",
        "options": {"Ya": "yes", "Tidak": "no"},
    },
    "FAVC": {
        "label": "Sering mengonsumsi makanan tinggi kalori",
        "options": {"Ya": "yes", "Tidak": "no"},
    },
    "CAEC": {
        "label": "Kebiasaan makan di antara waktu makan",
        "options": {
            "Tidak pernah": "no",
            "Kadang-kadang": "Sometimes",
            "Sering": "Frequently",
            "Selalu": "Always",
        },
    },
    "SMOKE": {
        "label": "Merokok",
        "options": {"Tidak": "no", "Ya": "yes"},
    },
    "SCC": {
        "label": "Memantau konsumsi kalori",
        "options": {"Tidak": "no", "Ya": "yes"},
    },
    "CALC": {
        "label": "Konsumsi alkohol",
        "options": {
            "Tidak pernah": "no",
            "Kadang-kadang": "Sometimes",
            "Sering": "Frequently",
            "Selalu": "Always",
        },
    },
    "MTRANS": {
        "label": "Moda transportasi utama",
        "options": {
            "Transportasi umum": "Public_Transportation",
            "Mobil": "Automobile",
            "Berjalan kaki": "Walking",
            "Sepeda motor": "Motorbike",
            "Sepeda": "Bike",
        },
    },
}

# ============================================================
# HELPER
# ============================================================
def metric_card(label, value, hint=""):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_metric(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.4f}" if abs(float(value)) <= 1 else f"{float(value):.2f}"
    return str(value)


def build_input_form():
    values = {}
    with st.form("obesity_prediction_form", clear_on_submit=False):
        st.markdown("#### 1. Data dasar dan fisik")
        cols = st.columns(3)
        basic_fields = ["Age", "Gender", "Height", "Weight"]
        for index, col_name in enumerate(basic_fields):
            target_col = cols[index % 3]
            if col_name in NUMERIC_FIELDS:
                cfg = NUMERIC_FIELDS[col_name]
                if "options" in cfg:
                    display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()), help=cfg["help"])
                    values[col_name] = cfg["options"][display]
                else:
                    values[col_name] = target_col.number_input(
                        cfg["label"], min_value=cfg["min"], max_value=cfg["max"],
                        value=cfg["value"], step=cfg["step"], format=cfg["format"], help=cfg["help"],
                    )
            elif col_name in CATEGORICAL_FIELDS:
                cfg = CATEGORICAL_FIELDS[col_name]
                display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()))
                values[col_name] = cfg["options"][display]

        st.divider()
        st.markdown("#### 2. Kebiasaan makan")
        food_fields = ["family_history_with_overweight", "FAVC", "FCVC", "NCP", "CAEC"]
        cols = st.columns(2)
        for index, col_name in enumerate(food_fields):
            target_col = cols[index % 2]
            if col_name in NUMERIC_FIELDS:
                cfg = NUMERIC_FIELDS[col_name]
                if "options" in cfg:
                    display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()), help=cfg["help"])
                    values[col_name] = cfg["options"][display]
                else:
                    values[col_name] = target_col.number_input(
                        cfg["label"], min_value=cfg["min"], max_value=cfg["max"],
                        value=cfg["value"], step=cfg["step"], format=cfg["format"], help=cfg["help"],
                    )
            elif col_name in CATEGORICAL_FIELDS:
                cfg = CATEGORICAL_FIELDS[col_name]
                display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()))
                values[col_name] = cfg["options"][display]

        st.divider()
        st.markdown("#### 3. Aktivitas dan gaya hidup")
        lifestyle_fields = ["CH2O", "FAF", "TUE", "SMOKE", "SCC", "CALC", "MTRANS"]
        cols = st.columns(2)
        for index, col_name in enumerate(lifestyle_fields):
            target_col = cols[index % 2]
            if col_name in NUMERIC_FIELDS:
                cfg = NUMERIC_FIELDS[col_name]
                if "options" in cfg:
                    display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()), help=cfg["help"])
                    values[col_name] = cfg["options"][display]
                else:
                    values[col_name] = target_col.number_input(
                        cfg["label"], min_value=cfg["min"], max_value=cfg["max"],
                        value=cfg["value"], step=cfg["step"], format=cfg["format"], help=cfg["help"],
                    )
            elif col_name in CATEGORICAL_FIELDS:
                cfg = CATEGORICAL_FIELDS[col_name]
                display = target_col.selectbox(cfg["label"], list(cfg["options"].keys()))
                values[col_name] = cfg["options"][display]

        # Pastikan urutan dan kolom sama persis seperti saat training.
        missing = [col for col in feature_columns if col not in values]
        if missing:
            st.error("Konfigurasi input belum tersedia untuk: " + ", ".join(missing))
            submitted = st.form_submit_button("Prediksi kategori", disabled=True, use_container_width=True)
        else:
            submitted = st.form_submit_button(
                "🔍  Prediksi tingkat obesitas", type="primary", use_container_width=True
            )

    if submitted and not missing:
        return pd.DataFrame([{col: values[col] for col in feature_columns}], columns=feature_columns)
    return None


# ============================================================
# SIDEBAR NAVIGASI
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <small>MACHINE LEARNING PROJECT</small>
            <h2>🩺 Obesity Insight</h2>
            <p>Classification & Prediction Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "MENU UTAMA",
        ["Beranda", "Prediksi", "Evaluasi Model", "Tentang"],
        label_visibility="visible",
    )
    st.divider()
    st.caption("UCI Obesity Levels Dataset")
    st.caption("Aplikasi demonstrasi akademik")

# ============================================================
# BERANDA
# ============================================================
if page == "Beranda":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">MACHINE LEARNING CLASSIFICATION SYSTEM</div>
            <h1>Klasifikasi Tingkat Obesitas</h1>
            <p>
                Sistem klasifikasi berbasis Machine Learning untuk mengelompokkan
                tingkat obesitas berdasarkan karakteristik fisik, pola konsumsi,
                dan aktivitas sehari-hari.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Ringkasan Model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Informasi model klasifikasi yang digunakan dalam aplikasi.</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Algoritma", artifact.get("best_model_name", "SVM RBF"), "Model terpilih dari notebook")
    with c2:
        metric_card("Jumlah fitur", str(len(feature_columns)), "Variabel masukan")
    with c3:
        classes = artifact.get("classes", getattr(model, "classes_", []))
        metric_card("Jumlah kategori", str(len(classes)), "Kelas klasifikasi")

    st.markdown("### Alur Penggunaan")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**01 · Isi data**")
        st.write("Masukkan karakteristik fisik dan kebiasaan sehari-hari.")
    with b:
        st.markdown("**02 · Proses klasifikasi**")
        st.write("Model mengolah data berdasarkan pola yang telah dipelajari.")
    with c:
        st.markdown("**03 · Lihat hasil**")
        st.write("Lihat kategori hasil klasifikasi dan probabilitas model.")

    st.markdown(
        '<div class="note">Catatan: sistem mengklasifikasikan kategori berdasarkan data yang dimasukkan, '
        'bukan memprediksi obesitas di masa mendatang. Hasil klasifikasi bukan diagnosis medis.</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# PREDIKSI
# ============================================================
elif page == "Prediksi":
    st.markdown('<div class="section-title">Prediksi tingkat obesitas</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Lengkapi seluruh informasi berikut. Gunakan data yang sesuai dengan kondisi yang ingin diuji.</div>',
        unsafe_allow_html=True,
    )
    input_df = build_input_form()

    if input_df is not None:
        try:
            prediction = model.predict(input_df)[0]
            st.session_state["last_prediction"] = str(prediction)
            st.session_state["last_input"] = input_df

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Hasil klasifikasi model</div>
                    <div class="result-value">{prediction}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                classes = getattr(model, "classes_", artifact.get("classes", []))
                prob_df = pd.DataFrame({
                    "Kategori": classes,
                    "Probabilitas": probabilities,
                }).sort_values("Probabilitas", ascending=False)
                prob_df["Persentase"] = prob_df["Probabilitas"] * 100

                st.markdown("### Distribusi probabilitas prediksi")
                st.caption("Probabilitas merupakan keluaran model, bukan kepastian kondisi kesehatan.")
                chart_df = prob_df.set_index("Kategori")[["Persentase"]]
                st.bar_chart(chart_df, horizontal=True, x_label="Probabilitas (%)")
                display_df = prob_df[["Kategori", "Persentase"]].copy()
                display_df["Persentase"] = display_df["Persentase"].map(lambda x: f"{x:.2f}%")
                st.dataframe(display_df, hide_index=True, use_container_width=True)
            else:
                st.info("Model ini tidak menyediakan keluaran probabilitas.")
            st.markdown(
                '<div class="note">Hasil ini hanya estimasi berdasarkan pola pada dataset. '
                'Jangan gunakan hasil aplikasi untuk menentukan diagnosis atau tindakan medis.</div>',
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error("Prediksi gagal dijalankan. Periksa kesesuaian fitur input dengan model.")
            st.code(str(exc))

# ============================================================
# EVALUASI MODEL
# ============================================================
elif page == "Evaluasi Model":
    st.markdown('<div class="section-title">Evaluasi model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Metrik evaluasi yang tersimpan bersama artefak model dari notebook pelatihan.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"**Model terpilih:** {artifact.get('best_model_name', 'Tidak dicantumkan')}")

    metrics = artifact.get("test_metrics", {})
    if isinstance(metrics, dict) and metrics:
        scalar_metrics = {
            key: value for key, value in metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }
        if scalar_metrics:
            cols = st.columns(min(4, len(scalar_metrics)))
            for index, (name, value) in enumerate(scalar_metrics.items()):
                with cols[index % len(cols)]:
                    metric_card(name.replace("_", " ").title(), format_metric(value), "Test set")
        else:
            st.info("Metrik tersimpan tersedia, tetapi formatnya tidak berupa angka tunggal.")
            st.json(metrics)
    else:
        st.info(
            "Informasi metrik test set tidak ditemukan di dalam file model. "
            "Silakan lihat hasil evaluasi lengkap pada notebook pelatihan."
        )

    st.markdown("### Informasi konfigurasi")
    config_rows = [
        {"Komponen": "Nama model", "Nilai": artifact.get("best_model_name", "Tidak tersedia")},
        {"Komponen": "Target", "Nilai": artifact.get("target_name", "Tidak tersedia")},
        {"Komponen": "Jumlah fitur", "Nilai": len(feature_columns)},
        {"Komponen": "Jumlah kelas", "Nilai": len(artifact.get("classes", []))},
    ]
    st.dataframe(pd.DataFrame(config_rows), hide_index=True, use_container_width=True)
    st.caption(
        "Metrik pada halaman ini ditampilkan dari artefak model. "
        "Jangan menganggap nilai yang tidak tersimpan sebagai hasil evaluasi."
    )

# ============================================================
# TENTANG
# ============================================================
elif page == "Tentang":
    st.markdown('<div class="section-title">Tentang Aplikasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Informasi mengenai tujuan, data, dan batasan sistem klasifikasi.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Tujuan Pengembangan")
    st.write(
        "Aplikasi ini dikembangkan sebagai implementasi Machine Learning untuk "
        "mengklasifikasikan tingkat obesitas berdasarkan karakteristik fisik, "
        "pola konsumsi, dan kebiasaan aktivitas sehari-hari. Model menggunakan "
        "algoritma Support Vector Machine (SVM) dengan kernel RBF untuk "
        "mengidentifikasi pola data dan menghasilkan salah satu dari tujuh kategori."
    )

    st.divider()
    st.markdown("### Sumber Data")
    st.write(
        "Dataset yang digunakan adalah **Estimation of Obesity Levels Based on "
        "Eating Habits and Physical Condition** dari UCI Machine Learning Repository. "
        "Dataset menjadi sumber data dalam proses pelatihan dan evaluasi model."
    )
    st.markdown(
        "[Lihat dataset di UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition)"
    )

    st.divider()
    st.markdown("### Variabel yang Digunakan")
    st.write("Model menggunakan 16 variabel masukan yang dikelompokkan sebagai berikut:")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Karakteristik fisik**")
        st.write("- Gender")
        st.write("- Age")
        st.write("- Height")
        st.write("- Weight")
        st.markdown("**Riwayat keluarga**")
        st.write("- family_history_with_overweight")
    with col2:
        st.markdown("**Pola konsumsi**")
        st.write("- FAVC")
        st.write("- FCVC")
        st.write("- NCP")
        st.write("- CAEC")
        st.write("- CH2O")
        st.write("- CALC")
        st.markdown("**Kebiasaan dan aktivitas**")
        st.write("- SMOKE")
        st.write("- SCC")
        st.write("- FAF")
        st.write("- TUE")
        st.write("- MTRANS")

    st.divider()
    st.markdown("### Kategori Klasifikasi")
    class_list = artifact.get("classes", getattr(model, "classes_", []))
    if len(class_list):
        class_labels = {
            "Insufficient_Weight": "Insufficient Weight",
            "Normal_Weight": "Normal Weight",
            "Overweight_Level_I": "Overweight Level I",
            "Overweight_Level_II": "Overweight Level II",
            "Obesity_Type_I": "Obesity Type I",
            "Obesity_Type_II": "Obesity Type II",
            "Obesity_Type_III": "Obesity Type III",
        }
        for index, class_name in enumerate(class_list, start=1):
            st.write(f"**{index}.** {class_labels.get(str(class_name), str(class_name).replace('_', ' '))}")
    else:
        st.info("Informasi kategori target tidak tersedia pada artefak model.")

    st.divider()
    st.markdown("### Batasan Sistem")
    st.markdown(
        """
        - Klasifikasi didasarkan pada pola yang dipelajari model dari dataset pelatihan.
        - Sistem mengelompokkan data yang dimasukkan, bukan memprediksi risiko obesitas di masa mendatang.
        - Hasil klasifikasi bukan diagnosis atau penilaian medis.
        - Kinerja model dapat dipengaruhi oleh kualitas data dan perbedaan karakteristik pengguna dengan data pelatihan.
        """
    )
    st.info(
        "Aplikasi ini dikembangkan untuk keperluan pembelajaran dan demonstrasi "
        "penerapan Machine Learning, bukan sebagai alat diagnosis kesehatan."
    )

st.markdown(
    '<div class="footer">OBESITY INSIGHT · MACHINE LEARNING CLASSIFICATION PROJECT</div>',
    unsafe_allow_html=True,
)
