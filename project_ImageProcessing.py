"""
APLIKASI DETEKSI KEKERUHAN AIR
Metode: Image Processing Klasik
Timeline: Minggu 1-4
Fitur: Single & Batch Processing, Multiple Methods, Dataset Management
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io
import os
import pandas as pd
from datetime import datetime

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Deteksi Kekeruhan Air - Image Processing",
    layout="wide",
    page_icon="💧",
    initial_sidebar_state="expanded"
)

# =====================================================
# INITIALIZE SESSION STATE
# =====================================================
if "menu" not in st.session_state:
    st.session_state.menu = "Home"

if "run_analysis" not in st.session_state:
    st.session_state.run_analysis = False

if "history" not in st.session_state:
    st.session_state.history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = []

# =====================================================
# FUNGSI UTILITAS
# =====================================================
def create_dataset_folder():
    """Membuat struktur folder dataset"""
    dataset_path = "dataset"
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
        categories = ["jernih", "sedikit_keruh", "keruh", "sangat_keruh"]
        for category in categories:
            cat_path = os.path.join(dataset_path, category)
            os.makedirs(cat_path, exist_ok=True)
    return dataset_path

def analyze_water_turbidity(gray_img, hsv_img, threshold_val):
    """
    Analisis kekeruhan air yang sederhana dan efektif
    gray_img: gambar grayscale
    hsv_img: gambar dalam format HSV
    threshold_val: nilai threshold
    """
    try:
        # Ekstrak Value channel dari HSV (kecerahan)
        value_channel = hsv_img[:,:,2]
        brightness_mean = np.mean(value_channel)
        brightness_std = np.std(value_channel)
        
        # 1. ANALISIS BRIGHTNESS - Air jernih lebih terang
        brightness_score = max(0, min(100, (255 - brightness_mean) / 255 * 100))
        
        # 2. ANALISIS UNIFORMITY - Air jernih lebih uniform (std rendah)
        uniformity_score = min(100, brightness_std)
        
        # 3. EDGE DETECTION - Air jernih memiliki sedikit edge
        # Adaptive threshold untuk edge detection
        if brightness_mean > 180:
            edge_low = max(50, threshold_val * 1.5)
            edge_high = edge_low * 2
        else:
            edge_low = threshold_val
            edge_high = threshold_val * 2
        
        edges = cv2.Canny(gray_img, edge_low, edge_high)
        edge_density = np.sum(edges > 0) / edges.size * 1000  # Scale untuk scoring
        
        # 4. DARK AREA DETECTION - Area gelap = partikel/kekeruhan
        # Threshold adaptif berdasarkan brightness
        if brightness_mean > 180:
            dark_threshold = 100
        elif brightness_mean > 150:
            dark_threshold = 80
        elif brightness_mean > 120:
            dark_threshold = 60
        else:
            dark_threshold = 40
        
        dark_mask = gray_img < dark_threshold
        dark_ratio = np.sum(dark_mask) / dark_mask.size * 500  # Scale untuk scoring
        
        # 5. FINAL SCORE dengan weighting yang disesuaikan
        # Untuk air jernih (terang), kurangi bobot brightness
        if brightness_mean > 160:
            # Prioritaskan uniformity dan sedikit edge
            final_score = (
                brightness_score * 0.2 +
                uniformity_score * 0.4 +
                edge_density * 0.2 +
                dark_ratio * 0.2
            )
        else:
            # Untuk gambar gelap, semua faktor penting
            final_score = (
                brightness_score * 0.3 +
                uniformity_score * 0.3 +
                edge_density * 0.2 +
                dark_ratio * 0.2
            )
        
        # Pastikan score antara 0-100
        final_score = max(0, min(100, final_score))
        
        # KLASIFIKASI BERDASARKAN MULTIPLE CRITERIA
        # Kriteria untuk air JERNIH:
        is_clear = (
            brightness_mean > 160 and      # Terang
            brightness_std < 30 and        # Uniform
            edge_density < 10 and          # Sedikit edge
            dark_ratio < 40                # Sedikit area gelap
        )
        
        # Kriteria untuk air SEDIKIT KERUH:
        is_slightly_turbid = (
            brightness_mean > 130 and
            brightness_std < 50 and
            edge_density < 25 and
            dark_ratio < 80
        )
        
        # Kriteria untuk air KERUH:
        is_turbid = (
            brightness_mean > 100 and
            brightness_std < 70 and
            edge_density < 40 and
            dark_ratio < 120
        )
        
        # Tentukan kategori
        if is_clear:
            category = "Jernih"
            category_score = 20
        elif is_slightly_turbid:
            category = "Sedikit Keruh"
            category_score = 45
        elif is_turbid:
            category = "Keruh"
            category_score = 70
        else:
            category = "Sangat Keruh"
            category_score = 90
        
        # Gabungkan final score dengan category score
        adjusted_score = (final_score * 0.7 + category_score * 0.3)
        
        return {
            "score": adjusted_score,
            "category": category,
            "brightness_mean": brightness_mean,
            "brightness_std": brightness_std,
            "edge_density": edge_density,
            "dark_ratio": dark_ratio,
            "edges": edges,
            "dark_mask": dark_mask,
            "final_raw_score": final_score
        }
        
    except Exception as e:
        st.error(f"Error dalam analisis: {str(e)}")
        return None

def get_recommended_params(category):
    """Mendapatkan parameter yang direkomendasikan berdasarkan kategori"""
    recommendations = {
        "Jernih": {
            "threshold": 140,
            "blur": 3,
            "normalize": True
        },
        "Sedikit Keruh": {
            "threshold": 100,
            "blur": 5,
            "normalize": True
        },
        "Keruh": {
            "threshold": 70,
            "blur": 7,
            "normalize": True
        },
        "Sangat Keruh": {
            "threshold": 50,
            "blur": 9,
            "normalize": True
        }
    }
    
    return recommendations.get(category, recommendations["Jernih"])
st.markdown("""
<style>

/* =====================================================
   BACKGROUND UTAMA
   ===================================================== */
.stApp,
.stAppViewContainer,
.main,
section[data-testid="stAppViewContainer"] {
    background: linear-gradient(
        135deg,
        #eef7ff 0%,
        #e6eeff 35%,
        #f5d9ee 70%,
        #fde7ef 100%
    ) !important;
}

section[data-testid="stHeader"],
section[data-testid="stToolbar"],
section[data-testid="stSidebar"] {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    background: transparent !important;
}

/* =====================================================
   BUTTON
   ===================================================== */
.stButton > button {
    background-color: #fde2e4 !important;
    color: #7a1f4b !important;
    border-radius: 12px;
    border: none;
    padding: 0.45em 1.2em;
    font-weight: 500;
    box-shadow: 0 4px 10px rgba(248,205,218,0.6);
}

/* =====================================================
   CARD UMUM
   ===================================================== */
.info-card {
    background: rgba(255,255,255,0.85);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 20px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.08);
}

.tips-box {
    background: linear-gradient(135deg,#eaf6ff,#fde6f2);
    border-left: 6px solid #f4a6c1;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 8px 18px rgba(0,0,0,0.08);
}

.analysis-mini {
    background: rgba(255,255,255,0.8);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 8px 18px rgba(0,0,0,0.08);
}

/* =====================================================
   HALAMAN TENTANG
   ===================================================== */
.about-grid {
    display: flex;
    gap: 24px;
    margin-top: 24px;
}

.about-box {
    flex: 1;
    background: rgba(255,255,255,0.85);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.08);
}

.about-box.method {
    background: linear-gradient(135deg,#eaf6ff,#ffffff);
}

.about-box.desc {
    background: linear-gradient(135deg,#fde6f2,#ffffff);
}

.about-title-card {
    background: rgba(255,255,255,0.9);
    border-radius: 18px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 10px 24px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)



# =====================================================
# NAVIGASI
# =====================================================
st.markdown("### 💧 Navigasi Aplikasi")
n1, n2, n3, n4 = st.columns(4)

with n1:
    if st.button("🏠 Home", use_container_width=True):
        st.session_state.menu = "Home"
        st.rerun()
with n2:
    if st.button("🔍 Analisis", use_container_width=True):
        st.session_state.menu = "Analisis"
        st.rerun()
with n3:
    if st.button("📊 Batch", use_container_width=True):
        st.session_state.menu = "Batch"
        st.rerun()
with n4:
    if st.button("ℹ️ About", use_container_width=True):
        st.session_state.menu = "Tentang"
        st.rerun()

st.markdown("---")

# =====================================================
# HALAMAN HOME (TIDAK ADA YANG DIHILANGKAN)
# =====================================================
if st.session_state.menu == "Home":

    # ===== JUDUL + MULAI ANALISIS SEJAJAR =====
    header_left, header_right = st.columns([3, 1])

    with header_left:
        st.markdown("# 💧 Deteksi Kekeruhan Air")
        st.markdown("### Aplikasi Analisis Kualitas Air Menggunakan Image Processing Klasik")

    with header_right:
        st.markdown("""
        <div class="analysis-mini">
        <b>🚀 Mulai Analisis</b>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔍 Analisis Tunggal", use_container_width=True):
            st.session_state.menu = "Analisis"
            st.rerun()

        if st.button("📊 Batch Processing", use_container_width=True):
            st.session_state.menu = "Batch"
            st.rerun()

    # ===== KONTEN UTAMA =====
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("""
        <div class="info-card">
        <h3>🎯 Tentang Aplikasi</h3>

        Aplikasi ini dirancang untuk menganalisis tingkat kekeruhan air menggunakan
        teknik <b>image processing klasik</b> tanpa machine learning.

        <b>Fitur Utama:</b>
        <ul>
            <li>✅ <b>Preprocessing</b>: Resize, Gaussian Blur, Normalisasi</li>
            <li>✅ <b>Analisis</b>: Edge Detection, Thresholding, Masking</li>
            <li>✅ <b>Visualisasi</b>: Multiple view methods, Overlay, Contour</li>
            <li>✅ <b>Scoring</b>: Sistem penilaian adaptif</li>
            <li>✅ <b>Batch Processing</b>: Analisis multiple gambar</li>
        </ul>

        <b>Metode Analisis:</b>
        <ol>
            <li><b>Color Analysis</b> – Analisis warna & kecerahan</li>
            <li><b>Edge Detection</b> – Deteksi partikel (Canny)</li>
            <li><b>Masking</b> – Segmentasi area keruh</li>
            <li><b>Scoring</b> – Perhitungan skor</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

        # ===== DATASET (UTUH) =====
        dataset_path = create_dataset_folder()
        categories = ["jernih","sedikit_keruh","keruh","sangat_keruh"]

        st.markdown("### 📁 Dataset Status")
        cols = st.columns(4)
        total = 0

        for i, cat in enumerate(categories):
            path = os.path.join(dataset_path, cat)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path)
                             if f.lower().endswith(('.jpg','.png','.jpeg'))])
                total += count
                with cols[i]:
                    st.metric(cat.title(), count)

        st.metric("📦 Total Gambar Dataset", total)

    with col_right:
        st.markdown("""
        <div class="tips-box">

        ### 💡 Tips Penggunaan

        1. **Untuk Air Jernih:**
           - Gunakan threshold tinggi (120–150)
           - Blur kecil (3–5)
           - Aktifkan normalisasi

        2. **Untuk Air Keruh:**
           - Gunakan threshold rendah (50–80)
           - Blur sedang (7–9)
           - Aktifkan normalisasi

        3. **Hasil Terbaik:**
           - Gunakan pencahayaan yang konsisten
           - Gambar fokus dan jelas
           - Background sederhana

        </div>
        """, unsafe_allow_html=True)





# =====================================================
# HALAMAN ANALISIS
# =====================================================
elif st.session_state.menu == "Analisis":
    st.markdown("## 🔍 Analisis Kekeruhan - Single Image")
    
    # Sumber Gambar
    sumber = st.radio(
        "Pilih sumber gambar:",
        ["Upload Sendiri", "Dataset Bawaan"],
        horizontal=True,
        key="source_select"
    )
    
    # SIDEBAR PARAMETER
    with st.sidebar:
        st.markdown("### ⚙️ Parameter Control")
        
        tab1, tab2 = st.tabs(["🛠️ Preprocessing", "📊 Parameter"])
        
        with tab1:
            st.markdown("**Pengolahan Awal**")
            
            resize_val = st.slider(
                "Ukuran Resize (px)",
                min_value=200,
                max_value=600,
                value=400,
                help="Ukuran gambar setelah resize"
            )
            
            blur_val = st.slider(
                "Gaussian Blur",
                min_value=1,
                max_value=15,
                value=5,
                step=2,
                help="Ukuran kernel blur (harus ganjil)"
            )
            
            normalize = st.checkbox(
                "Normalisasi Intensitas",
                value=True,
                help="Normalisasi rentang intensitas ke 0-255"
            )
            
        with tab2:
            st.markdown("**Parameter Analisis**")
            
            threshold = st.slider(
                "Threshold Deteksi",
                min_value=10,
                max_value=200,
                value=100,
                help="Nilai threshold untuk deteksi area"
            )
            
            st.markdown("**Metode Visualisasi**")
            
            method = st.radio(
                "Pilih tampilan:",
                [
                    "Perbandingan",
                    "Fokus Edge",
                    "Mask Kekeruhan",
                    "Analisis Lengkap"
                ],
                index=0
            )
        
        st.markdown("---")
        
        if st.button("🔄 Reset Parameter", use_container_width=True):
            st.session_state.run_analysis = False
            st.rerun()
    
    # UPLOAD ATAU PILIH GAMBAR
    uploaded = None
    img_source = None
    
    if sumber == "Upload Sendiri":
        uploaded = st.file_uploader(
            "📤 Upload Gambar Air",
            type=["jpg", "jpeg", "png"],
            help="Upload gambar air yang ingin dianalisis"
        )
        if uploaded:
            img_source = uploaded
            
    else:  # Dataset Bawaan
        dataset_path = create_dataset_folder()
        all_images = []
        
        # Collect all images from dataset
        for category in ["jernih", "sedikit_keruh", "keruh", "sangat_keruh"]:
            cat_path = os.path.join(dataset_path, category)
            if os.path.exists(cat_path):
                images = [f for f in os.listdir(cat_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                for img in images:
                    all_images.append(os.path.join(category, img))
        
        if all_images:
            selected = st.selectbox(
                "📂 Pilih Gambar dari Dataset",
                all_images,
                format_func=lambda x: f"{os.path.dirname(x).title()} - {os.path.basename(x)}"
            )
            img_source = os.path.join(dataset_path, selected)
            
            # Show preview
            if img_source:
                st.image(img_source, caption="Preview Gambar", width=300)
        else:
            st.warning("Dataset belum berisi gambar. Silakan upload gambar sendiri.")
    
    # TOMBOL PROSES
    if img_source:
        st.markdown("---")
        
        if st.button("🚀 Proses Analisis", use_container_width=True, type="primary"):
            st.session_state.run_analysis = True
            st.rerun()
    
    # PROSES ANALISIS UTAMA
    if img_source and st.session_state.run_analysis:
        try:
            with st.spinner("🔬 Menganalisis kekeruhan air..."):
                # Load image
                if isinstance(img_source, str):
                    img = Image.open(img_source).convert("RGB")
                else:
                    img = Image.open(img_source).convert("RGB")
                
                original_np = np.array(img)
                
                # Resize for processing
                img_resized = cv2.resize(original_np, (resize_val, resize_val))
                
                # Convert to HSV for color analysis
                hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
                
                # Apply blur
                img_blur = cv2.GaussianBlur(img_resized, (blur_val, blur_val), 0)
                
                # Normalize if selected
                if normalize:
                    img_blur = cv2.normalize(img_blur, None, 0, 255, cv2.NORM_MINMAX)
                
                # Convert to grayscale
                gray = cv2.cvtColor(img_blur, cv2.COLOR_RGB2GRAY)
                
                # ANALISIS DENGAN METODE KITA
                results = analyze_water_turbidity(gray, hsv, threshold)
                
                if results is None:
                    st.error("Gagal menganalisis gambar")
                    st.stop()
                
                # Buat visualisasi
                edges = results['edges']
                dark_mask = results['dark_mask']
                
                # Overlay untuk visualisasi
                overlay = img_resized.copy()
                overlay[dark_mask] = [255, 0, 0]  # Merah untuk area keruh
                
                # Combined visualization
                combined = img_resized.copy()
                combined[dark_mask] = [255, 100, 100]  # Light red
                combined[edges > 0] = [100, 255, 100]  # Light green untuk edges
                
                st.success("✅ Analisis berhasil!")
                
        except Exception as e:
            st.error(f"❌ Error dalam processing: {str(e)}")
            st.stop()
        
        # TAMPILKAN HASIL VISUAL
        st.markdown("### 📊 Hasil Visualisasi")
        
        if method == "Perbandingan":
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(original_np, caption="🖼️ Gambar Asli", use_container_width=True)
            with col2:
                st.image(gray, caption="⚙️ Grayscale Processed", use_container_width=True)
            with col3:
                st.image(overlay, caption="🎭 Area Keruh (Merah)", use_container_width=True)
                
        elif method == "Fokus Edge":
            col1, col2 = st.columns(2)
            with col1:
                st.image(
                    img_resized,
                    caption="Gambar Diproses",
                    width=300
                )
            with col2:
                st.image(
                    edges,
                    caption="Edge Detection",
                    width=300
                )

                
        elif method == "Mask Kekeruhan":
            col1, col2 = st.columns(2)
            with col1:
                st.image(
                    img_resized,
                    caption="Gambar Diproses",
                    width=300
                )
            with col2:
                mask_display = dark_mask.astype(np.uint8) * 255
                st.image(
                    mask_display,
                    caption="Mask Area Keruh",
                    width=300
                )
                
        elif method == "Analisis Lengkap":
            cols = st.columns(4)
            views = [
                ("Asli", original_np),
                ("Grayscale", gray),
                ("Edges", edges),
                ("Overlay", overlay)
            ]
            for col, (title, img_view) in zip(cols, views):
                with col:
                    st.image(img_view, caption=title, use_container_width=True)
        
        # TAMPILKAN METRIK DAN SKOR
        st.markdown("### 📈 Hasil Analisis")
        
        # Get category with appropriate CSS class
        category = results['category']
        if category == "Jernih":
            category_class = "category-jernih"
            category_icon = "💧"
        elif category == "Sedikit Keruh":
            category_class = "category-sedikit"
            category_icon = "🌊"
        elif category == "Keruh":
            category_class = "category-keruh"
            category_icon = "🌫️"
        else:
            category_class = "category-sangat"
            category_icon = "⚠️"
        
        # Score and Category
        col_score, col_category = st.columns(2)
        
        with col_score:
            st.markdown(f"""
            <div class='metric-card'>
                <h3 style='margin:0;'>🎯 Skor Kekeruhan</h3>
                <h1 style='margin:0; font-size: 3em;'>{results['score']:.1f}</h1>
                <p style='margin:0; opacity:0.8;'>dari 100 (semakin tinggi semakin keruh)</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Progress bar sederhana
            progress_value = results['score'] / 100
            st.progress(progress_value)
        
        with col_category:
            st.markdown(f"""
            <div class='{category_class}' style='padding: 20px; border-radius: 10px; text-align: center;'>
                <h1 style='font-size: 3em; margin: 0;'>{category_icon}</h1>
                <h2 style='margin:10px 0;'>{category}</h2>
                <p style='margin:0; font-size: 0.9em;'>
                    Kecerahan: {results['brightness_mean']:.0f}/255
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Detail Metrik
        st.markdown("#### 📊 Detail Metrik")
        
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("💡 Kecerahan", f"{results['brightness_mean']:.1f}")
            st.caption("0-255 (semakin tinggi semakin terang)")
        
        with metric_cols[1]:
            st.metric("📐 Uniformitas", f"{results['brightness_std']:.1f}")
            st.caption("Standar deviasi (semakin rendah semakin uniform)")
        
        with metric_cols[2]:
            edge_percent = results['edge_density'] / 10
            st.metric("📏 Edge Density", f"{edge_percent:.1f}%")
            st.caption("Kepadatan edge/tepi")
        
        with metric_cols[3]:
            dark_percent = results['dark_ratio'] / 5
            st.metric("🎭 Area Gelap", f"{dark_percent:.1f}%")
            st.caption("Area yang terdeteksi sebagai keruh")
        
        # HISTOGRAM
        st.markdown("#### 📉 Histogram Intensitas")
        
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(gray.ravel(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, 
                   label=f'Threshold: {threshold}')
        ax.set_xlabel('Intensitas Pixel')
        ax.set_ylabel('Frekuensi')
        ax.set_title('Distribusi Intensitas Gambar')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # REKOMENDASI
        st.markdown("#### 💡 Interpretasi Hasil")
        
        if category == "Jernih":
            st.success("""
            **✅ Air dalam kondisi BAIK**
            - Tingkat kekeruhan rendah
            - Warna jernih dan bening
            - Cocok untuk konsumsi setelah dimasak
            - Sedikit partikel terlihat
            """)
        elif category == "Sedikit Keruh":
            st.warning("""
            **⚠️ Air dalam kondisi CUKUP BAIK**
            - Ada partikel terlihat
            - Disarankan untuk disaring sebelum dikonsumsi
            - Masih relatif aman untuk penggunaan sehari-hari
            - Perlu perhatian lebih
            """)
        elif category == "Keruh":
            st.error("""
            **❌ Air dalam kondisi TIDAK BAIK**
            - Tingkat kekeruhan tinggi
            - Banyak partikel terlihat
            - Tidak disarankan untuk dikonsumsi langsung
            - Perlu proses penyaringan lanjutan
            """)
        else:
            st.error("""
            **🚫 Air dalam kondisi SANGAT TIDAK BAIK**
            - Sangat keruh dan berbahaya
            - Tidak layak konsumsi
            - Membutuhkan treatment khusus
            - Hindari penggunaan langsung
            """)
        
        # DOWNLOAD HASIL
        st.markdown("### 💾 Download Hasil")
        
        dl_cols = st.columns(2)
        
        with dl_cols[0]:
            # Download overlay image
            buf_overlay = io.BytesIO()
            Image.fromarray(overlay).save(buf_overlay, format="PNG")
            st.download_button(
                label="⬇️ Download Gambar Hasil",
                data=buf_overlay.getvalue(),
                file_name="hasil_kekeruhan.png",
                mime="image/png",
                use_container_width=True
            )
        
        with dl_cols[1]:
            # Download analysis report
            report = f"""LAPORAN ANALISIS KEKERUHAN AIR
===============================
Tanggal: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

HASIL ANALISIS:
- Skor Kekeruhan: {results['score']:.2f}/100
- Kategori: {category}
- Kecerahan Rata-rata: {results['brightness_mean']:.2f}
- Standar Deviasi: {results['brightness_std']:.2f}
- Edge Density: {results['edge_density']:.2f}
- Area Gelap: {results['dark_ratio']:.2f}

PARAMETER YANG DIGUNAKAN:
- Ukuran Resize: {resize_val}px
- Gaussian Blur: {blur_val}
- Threshold: {threshold}
- Normalisasi: {'Ya' if normalize else 'Tidak'}

REKOMENDASI:
{category} - {'Air layak konsumsi dengan perlakuan sesuai kategori' if 'Jernih' in category else 'Perlu treatment lebih lanjut'}
"""
            
            st.download_button(
                label="📄 Download Laporan",
                data=report.encode('utf-8'),
                file_name="laporan_kekeruhan.txt",
                mime="text/plain",
                use_container_width=True
            )

# =====================================================
# HALAMAN BATCH PROCESSING
# =====================================================
elif st.session_state.menu == "Batch":
    st.markdown("## 📊 Batch Processing")
    
    st.info("""
    **Batch Processing** memungkinkan Anda menganalisis beberapa gambar sekaligus.
    Upload beberapa gambar atau gunakan gambar dari dataset untuk analisis massal.
    """)
    
    # Upload multiple files
    uploaded_files = st.file_uploader(
        "📤 Upload Multiple Gambar",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Pilih beberapa gambar untuk dianalisis sekaligus"
    )
    
    batch_images = []
    
    if uploaded_files:
        batch_images = uploaded_files
    
    # Batch parameters
    st.sidebar.markdown("### ⚙️ Parameter Batch")
    
    batch_resize = st.sidebar.slider(
        "Resize untuk Batch",
        200, 500, 300
    )
    
    batch_threshold = st.sidebar.slider(
        "Threshold untuk Batch",
        50, 200, 100
    )
    
    if batch_images and st.button("🚀 Jalankan Batch Analysis", use_container_width=True):
        results = []
        progress_bar = st.progress(0)
        
        for idx, img_file in enumerate(batch_images):
            try:
                # Update progress
                progress = (idx + 1) / len(batch_images)
                progress_bar.progress(progress)
                
                # Process image
                img = Image.open(img_file).convert("RGB")
                img_np = np.array(img)
                img_resized = cv2.resize(img_np, (batch_resize, batch_resize))
                hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
                gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
                
                # Simple analysis
                brightness = np.mean(hsv[:,:,2])
                
                # Simple score calculation
                if brightness > 180:
                    score = 20
                elif brightness > 150:
                    score = 40
                elif brightness > 120:
                    score = 60
                elif brightness > 90:
                    score = 80
                else:
                    score = 95
                
                # Simple categorization
                if score < 30:
                    category = "Jernih"
                elif score < 55:
                    category = "Sedikit Keruh"
                elif score < 75:
                    category = "Keruh"
                else:
                    category = "Sangat Keruh"
                
                results.append({
                    "Nama File": img_file.name,
                    "Skor": score,
                    "Kategori": category,
                    "Kecerahan": round(brightness, 1)
                })
                
            except Exception as e:
                st.warning(f"Error processing {img_file.name}: {str(e)}")
        
        progress_bar.empty()
        
        if results:
            st.success(f"✅ Batch processing selesai! {len(results)} gambar diproses.")
            
            # Convert to DataFrame
            results_df = pd.DataFrame(results)
            
            # Display table
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            
            # Summary statistics
            st.markdown("### 📈 Statistik Summary")
            
            stat_cols = st.columns(3)
            with stat_cols[0]:
                st.metric("Total Gambar", len(results))
            with stat_cols[1]:
                avg_score = results_df["Skor"].mean()
                st.metric("Rata-rata Skor", f"{avg_score:.1f}")
            with stat_cols[2]:
                most_common = results_df["Kategori"].mode()[0]
                st.metric("Kategori Terbanyak", most_common)
            
            # Download results
            st.markdown("### 💾 Download Hasil Batch")
            
            csv = results_df.to_csv(index=False, encoding='utf-8')
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="batch_results.csv",
                mime="text/csv",
                use_container_width=True
            )

# =====================================================
# HALAMAN TENTANG
# =====================================================
elif st.session_state.menu == "Tentang":

    st.markdown("""
        <div class="about-title-card">
            <h2>💧 Tentang Aplikasi Deteksi Kekeruhan Air</h2>
            <p>Aplikasi berbasis Image Processing Klasik</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class="about-grid">
        
        <div class="about-box desc">
            <h3>🎯 Deskripsi Proyek</h3>

        <p>
        Aplikasi Deteksi Kekeruhan Air dikembangkan sebagai implementasi
        <b>image processing klasik</b> untuk analisis kualitas air
        tanpa menggunakan machine learning.
        </p>
            
        <b>Teknologi yang Digunakan:</b>
        <ul>
            <li>Python 3.x</li>
            <li>Streamlit (Web Interface)</li>
            <li>OpenCV (Image Processing)</li>
            <li>NumPy (Komputasi Numerik)</li>
            <li>Matplotlib (Visualisasi)</li>
        </ul>
        
        <p>
        👥 Untuk Informasi Lebih Lanjut
        Aplikasi ini dikembangkan sebagai proyek pembelajaran image processing.
        Untuk pertanyaan atau saran, silakan hubungi pengembang.
        </p>
        </div>

        <div class="about-box method">
            <h3>🔬 Metode Analisis</h3>

        <b>1. Preprocessing</b>
        <ul>
            <li>Resize gambar</li>
            <li>Gaussian Blur (noise reduction)</li>
            <li>Normalisasi intensitas</li>
        </ul>

        <b>2. Feature Extraction</b>
        <ul>
            <li>Analisis kecerahan</li>
            <li>Edge Detection (Canny)</li>
            <li>Thresholding</li>
        </ul>
        
        <b>3. Classification</b>
        <ul>
            <li>Scoring system multi-kriteria</li>
            <li>Kategori: Jernih – Sangat Keruh</li>
            <li>Adaptive threshold</li>
        </ul>
        </div>

        </div>
        <!-- KOTAK TERIMA KASIH (TENGAH) -->
        <div style="display:flex; justify-content:center; margin-top:30px;">
            <div class="about-box" style="max-width:650px; text-align:center;">
                <h3>🙏 Terima Kasih</h3>

         <p>
            Terima kasih telah menggunakan aplikasi deteksi kekeruhan air.
        </p>

        <p>
            Semoga aplikasi ini bermanfaat untuk pembelajaran dan
            penelitian Anda.
        </p>
        </div>
        </div>
        """, unsafe_allow_html=True)
       

# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.caption("💧 Deteksi Kekeruhan Air | Image Processing Klasik | © 2025")
