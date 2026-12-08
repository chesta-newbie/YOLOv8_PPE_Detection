import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
import time
import math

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
    run_camera = st.checkbox("Aktifkan Kamera Sektor", value=False)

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

# =====================================================================
# CONFIG 4: LOOP UTAMA JALUR DETEKSI COMPUTER VISION
# =====================================================================
if run_camera:
    cap = cv2.VideoCapture(0)
    log_history = []

    while cap.isOpened() and run_camera:
        success, frame = cap.read()
        if not success:
            st.error("Gagal membaca feed dari kamera.")
            break

        # =====================================================================
        # TRIK 1: Turunkan Confidence Threshold ke 0.12 (Memaksa Deteksi Lemah Muncul)
        # =====================================================================
        results = model.predict(frame, conf=0.12, verbose=False)
        
        total_pekerja = 0
        total_pelanggaran = 0
        list_pelanggaran_frame_ini = []

        # Bongkar data koordinat dan kelas objek yang dideteksi YOLO
        for box in results[0].boxes:
            label_index = int(box.cls[0])
            nama_label = model.names[label_index].lower()
            
            if nama_label in KELAS_DIABAIKAN:
                continue
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # --- LOGIKA HITUNG SKOR K3 (SUDAH DIPERBAIKI SENSITIVITASNYA) ---
            if nama_label == 'person':
                total_pekerja += 1
                
            # Jika objek mengandung kata 'no-' (misal: 'no-hardhat', 'no-safety vest')
            if 'no-' in nama_label:
                total_pelanggaran += 1
                list_pelanggaran_frame_ini.append(nama_label.upper())
                warna_kotak = (0, 0, 255) # Merah menyala untuk pelanggaran
            else:
                warna_kotak = (0, 255, 0) # Hijau untuk objek patuh/aman

            # =====================================================================
            # TRIK 2: Menyembunyikan Angka Confidence Score pada Bounding Box
            # Kita hanya menuliskan string nama_label tanpa variabel box.conf
            # =====================================================================
            cv2.rectangle(frame, (x1, y1), (x2, y2), warna_kotak, 2)
            cv2.putText(frame, f"{nama_label.upper()}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna_kotak, 2)

        # --- HITUNG RUMUS SAFETY INDEX (SAFETY NET UNTUK WEBCAM CLOSE-UP) ---
        # Solusi jika kamera terlalu dekat sehingga badan ('person') hilang namun kepala pelanggaran terbaca
        if total_pelanggaran > 0 and total_pekerja == 0:
            total_pekerja = 1
            
        if total_pelanggaran > total_pekerja * 5:
            total_pekerja = math.ceil(total_pelanggaran / 5)  # ← disesuaikan, 1 orang max 5 pelanggaran

        # Kalkulasi Skor Akhir Kepatuhan Sektor
        APD_PER_PEKERJA = 5  # Jumlah jenis APD wajib: hardhat, vest, mask, gloves, boots (sesuaikan)

        if total_pekerja > 0:
            max_pelanggaran = total_pekerja * APD_PER_PEKERJA
            safety_score = max(0.0, ((max_pelanggaran - total_pelanggaran) / max_pelanggaran) * 100)
        else:
            safety_score = 100.0

        # --- UPDATE TAMPILAN INDIKATOR KANAN SECARA DINAMIS ---
        skor_placeholder.metric(label="Skor Kepatuhan Sektor", value=f"{safety_score:.1f}%")

        # Logika warna banner berdasarkan keberadaan pelanggaran (Lebih Akurat)
        if total_pelanggaran > 0 or safety_score < 100.0:
            banner_placeholder.error(f"DANGER! Terdeteksi {total_pelanggaran} Pelanggaran APD!")
            
            for p in set(list_pelanggaran_frame_ini):
                timestamp = time.strftime("%H:%M:%S")
                log_entry = f" {timestamp} - {zona_terpilih} - Terdeteksi {p}"
                if log_entry not in log_history:
                    log_history.insert(0, log_entry)
        else:
            banner_placeholder.success("AMAN. Seluruh pekerja mematuhi standar APD K3.")

        # Update Box Riwayat Log Aktivitas
        log_text = "\n\n".join(log_history[:5]) if log_history else "Belum ada catatan pelanggaran."
        log_placeholder.info(f"**Riwayat Aktivitas Sektor:**\n\n{log_text}")

        # Tampilkan frame bersih hasil pemrosesan OpenCV ke dashboard Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    cap.release()
else:
    frame_placeholder.warning("Kamera dinonaktifkan. Silakan centang 'Aktifkan Kamera Sektor' di sidebar untuk memulai.")