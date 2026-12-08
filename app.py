import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
import time
import math
import numpy as np

# =====================================================================
# CONFIG 1: PENGATURAN HALAMAN UTAMA STREAMLIT
# =====================================================================
st.set_page_config(page_title="Safety Monitoring K3", layout="wide")
st.title("Zone-Based Safety Monitoring System")

# Load Model YOLO hasil training dari folder models
@st.cache_resource
def load_yolo_model():
    return YOLO("models/best2.pt")

model = load_yolo_model()

# Daftar kelas yang diputuskan untuk diabaikan kodenya
KELAS_DIABAIKAN = ['abaikan_fall', 'abaikan_ladder', 'abaikan_cone']

# =====================================================================
# CONFIG 2: SIDEBAR (NAVIGASI SEKTOR & DATA MANDOR)
# =====================================================================
with st.sidebar:
    st.header("Navigasi Sektor Proyek")
    zona_terpilih = st.selectbox(
        "Pilih Zona CCTV:",
        ["Sektor A - Pengecoran", "Sektor B - Pengelasan", "Sektor C - Logistik"]
    )

    st.divider()
    st.subheader("Mandor Penanggung Jawab")
    if "Sektor A" in zona_terpilih:
        st.info("**Nama:** Pak Budi\n\n**Kontak:** 0812-3456-7890")
    elif "Sektor B" in zona_terpilih:
        st.info("**Nama:** Pak Santoso\n\n**Kontak:** 0819-8765-4321")
    else:
        st.info("**Nama:** Pak Joko\n\n**Kontak:** 0815-1122-3344")

    st.divider()
    sumber_gambar = st.radio(
        "Sumber Deteksi",
        ["Kamera Browser", "Upload Gambar", "Nonaktif"]
    )

# =====================================================================
# CONFIG 3: TATA LETAK DASHBOARD (KOLOM VIDEO & KOLOM STATISTIK)
# =====================================================================
col_video, col_skor = st.columns([7, 3])

with col_video:
    st.subheader(f"Live Feed: {zona_terpilih}")
    frame_placeholder = st.empty()

with col_skor:
    st.subheader("Site Safety Index")
    skor_placeholder = st.empty()
    banner_placeholder = st.empty()
    log_placeholder = st.empty()


def baca_gambar(file_uploaded):
    data = np.frombuffer(file_uploaded.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def analisis_frame(frame):
    results = model.predict(frame, conf=0.12, verbose=False)

    total_pekerja = 0
    total_pelanggaran = 0
    list_pelanggaran_frame_ini = []

    for box in results[0].boxes:
        label_index = int(box.cls[0])
        nama_label = model.names[label_index].lower()

        if nama_label in KELAS_DIABAIKAN:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if nama_label == 'person':
            total_pekerja += 1

        if 'no-' in nama_label:
            total_pelanggaran += 1
            list_pelanggaran_frame_ini.append(nama_label.upper())
            warna_kotak = (0, 0, 255)
        else:
            warna_kotak = (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), warna_kotak, 2)
        cv2.putText(frame, f"{nama_label.upper()}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna_kotak, 2)

    if total_pelanggaran > 0 and total_pekerja == 0:
        total_pekerja = 1

    if total_pelanggaran > total_pekerja * 5:
        total_pekerja = math.ceil(total_pelanggaran / 5)

    APD_PER_PEKERJA = 5

    if total_pekerja > 0:
        max_pelanggaran = total_pekerja * APD_PER_PEKERJA
        safety_score = max(0.0, ((max_pelanggaran - total_pelanggaran) / max_pelanggaran) * 100)
    else:
        safety_score = 100.0

    return frame, safety_score, total_pelanggaran, list_pelanggaran_frame_ini


def tampilkan_hasil(frame, safety_score, total_pelanggaran, daftar_pelanggaran):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    skor_placeholder.metric(label="Skor Kepatuhan Sektor", value=f"{safety_score:.1f}%")

    if total_pelanggaran > 0 or safety_score < 100.0:
        banner_placeholder.error(f"DANGER! Terdeteksi {total_pelanggaran} Pelanggaran APD!")

        log_history = st.session_state.setdefault("log_history", [])
        for p in set(daftar_pelanggaran):
            timestamp = time.strftime("%H:%M:%S")
            log_entry = f" {timestamp} - {zona_terpilih} - Terdeteksi {p}"
            if log_entry not in log_history:
                log_history.insert(0, log_entry)
    else:
        banner_placeholder.success("AMAN. Seluruh pekerja mematuhi standar APD K3.")

    log_text = "\n\n".join(st.session_state.setdefault("log_history", [])[:5]) or "Belum ada catatan pelanggaran."
    log_placeholder.info(f"**Riwayat Aktivitas Sektor:**\n\n{log_text}")


# =====================================================================
# CONFIG 4: JALUR INPUT & DETEKSI COMPUTER VISION
# =====================================================================
if sumber_gambar == "Kamera Browser":
    gambar = st.camera_input("Ambil gambar dari kamera browser")

    if gambar is not None:
        frame = baca_gambar(gambar)
        if frame is not None:
            frame, skor, pelanggaran, daftar = analisis_frame(frame)
            tampilkan_hasil(frame, skor, pelanggaran, daftar)
    else:
        frame_placeholder.info("Klik tombol kamera untuk mengambil gambar, lalu deteksi akan dijalankan.")

elif sumber_gambar == "Upload Gambar":
    uploaded = st.file_uploader(
        "Upload gambar untuk dianalisis",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded is not None:
        frame = baca_gambar(uploaded)
        if frame is not None:
            frame, skor, pelanggaran, daftar = analisis_frame(frame)
            tampilkan_hasil(frame, skor, pelanggaran, daftar)
        else:
            st.error("Gambar tidak dapat dibaca.")
    else:
        frame_placeholder.info("Upload gambar (JPG/PNG/WebP) untuk menjalankan deteksi.")

else:
    frame_placeholder.warning("Kamera dinonaktifkan. Pilih 'Kamera Browser' atau 'Upload Gambar' di sidebar untuk memulai.")
