
import streamlit as st
import cv2
import numpy as np
import time

from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from detector import load_yolo_model, analisis_frame
from video_processor import (
    DetectionStats,
    create_video_frame_callback
)


# ============================================================
# CONFIG 1: STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Safety Monitoring K3",
    layout="wide"
)

st.title("Zone-Based Safety Monitoring System")


# ============================================================
# CONFIG 2: SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Navigasi Sektor Proyek")

    zona_terpilih = st.selectbox(
        "Pilih Zona CCTV:",
        [
            "Sektor A - Pengecoran",
            "Sektor B - Pengelasan",
            "Sektor C - Logistik"
        ]
    )

    st.divider()

    st.subheader("Mandor Penanggung Jawab")

    if "Sektor A" in zona_terpilih:

        st.info(
            "**Nama:** Pak Budi\n\n"
            "**Kontak:** 0812-3456-7890"
        )

    elif "Sektor B" in zona_terpilih:

        st.info(
            "**Nama:** Pak Santoso\n\n"
            "**Kontak:** 0819-8765-4321"
        )

    else:

        st.info(
            "**Nama:** Pak Joko\n\n"
            "**Kontak:** 0815-1122-3344"
        )

    st.divider()

    sumber_gambar = st.radio(
        "Sumber Deteksi",
        [
            "Kamera Browser",
            "Upload Gambar",
            "Nonaktif"
        ]
    )


# ============================================================
# CONFIG 3: SESSION STATE
# ============================================================

if "detection_stats" not in st.session_state:
    st.session_state.detection_stats = DetectionStats()

if "log_history" not in st.session_state:
    st.session_state.log_history = []


# ============================================================
# CONFIG 4: DASHBOARD LAYOUT
# ============================================================

col_video, col_skor = st.columns([7, 3])

with col_video:

    st.subheader(f"Live Feed: {zona_terpilih}")

    video_placeholder = st.empty()

with col_skor:

    st.subheader("Site Safety Index")

    skor_placeholder = st.empty()

    banner_placeholder = st.empty()

    log_placeholder = st.empty()


# ============================================================
# CONFIG 5: IMAGE PROCESSING
# ============================================================

def baca_gambar(file_uploaded):

    data = np.frombuffer(
        file_uploaded.read(),
        dtype=np.uint8
    )

    return cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )


# ============================================================
# CONFIG 6: DISPLAY DASHBOARD RESULTS
# ============================================================


def tampilkan_hasil(
    safety_score,
    total_pelanggaran,
    daftar_pelanggaran
):

    skor_placeholder.metric(
        label="Skor Kepatuhan Sektor",
        value=f"{safety_score:.1f}%"
    )

    if total_pelanggaran > 0:

        banner_placeholder.error(
            f"DANGER! Terdeteksi {total_pelanggaran} "
            "Pelanggaran APD!"
        )

    else:

        banner_placeholder.success(
            "AMAN. Seluruh pekerja mematuhi standar APD K3."
        )

    log_text = "\n\n".join(
        st.session_state.log_history[:5]
    )

    if not log_text:
        log_text = "Belum ada catatan pelanggaran."

    log_placeholder.info(
        f"**Riwayat Aktivitas Sektor:**\n\n{log_text}"
    )


    # Catat pelanggaran baru
    for p in set(daftar_pelanggaran):

        timestamp = time.strftime("%H:%M:%S")

        log_entry = (
            f"{timestamp} - {zona_terpilih} "
            f"- Terdeteksi {p}"
        )

        if log_entry not in st.session_state.log_history:

            st.session_state.log_history.insert(
                0,
                log_entry
            )

    log_text = "\n\n".join(
        st.session_state.log_history[:5]
    )

    if not log_text:
        log_text = "Belum ada catatan pelanggaran."

    log_placeholder.info(
        f"**Riwayat Aktivitas Sektor:**\n\n{log_text}"
    )


# ============================================================
# CONFIG 7: BROWSER CAMERA - REAL TIME WEBRTC
# ============================================================

if sumber_gambar == "Kamera Browser":

    st.info(
        "Izinkan akses kamera browser untuk memulai "
        "Real-Time PPE Detection."
    )

    stats = st.session_state.detection_stats

    callback = create_video_frame_callback(stats)

    RTC_CONFIGURATION = {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    }

    with col_video:

        ctx = webrtc_streamer(
            key="ppe-detection",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_frame_callback=callback,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True
        )

    # Update dashboard selama video berjalan
    if ctx.state.playing:

        last_logged = set()

        while ctx.state.playing:

            hasil = stats.get()

            safety_score = hasil["safety_score"]

            total_pelanggaran = hasil["total_pelanggaran"]

            daftar = hasil["daftar_pelanggaran"]

            tampilkan_hasil(
                safety_score,
                total_pelanggaran,
                daftar
            )

            # Hindari mencatat pelanggaran
            # yang sama berulang kali pada setiap polling.
            current_violations = set(daftar)

            last_logged.intersection_update(
                current_violations
            )

            for p in current_violations - last_logged:

                timestamp = time.strftime("%H:%M:%S")

                log_entry = (
                    f"{timestamp} - {zona_terpilih} "
                    f"- Terdeteksi {p}"
                )

                st.session_state.log_history.insert(
                    0,
                    log_entry
                )

                last_logged.add(p)

            # Batasi riwayat
            st.session_state.log_history = (
                st.session_state.log_history[:50]
            )

            time.sleep(0.5)


# ============================================================
# CONFIG 8: IMAGE UPLOAD
# ============================================================

elif sumber_gambar == "Upload Gambar":

    with col_video:

        uploaded = st.file_uploader(
            "Upload gambar untuk dianalisis",
            type=[
                "jpg",
                "jpeg",
                "png",
                "webp"
            ]
        )

        if uploaded is not None:

            frame = baca_gambar(uploaded)

            if frame is not None:

                model = load_yolo_model()

                frame, skor, pelanggaran, daftar = (
                    analisis_frame(frame, model)
                )

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                video_placeholder.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )

                tampilkan_hasil(
                    skor,
                    pelanggaran,
                    daftar
                )

            else:

                st.error("Gambar tidak dapat dibaca.")


# ============================================================
# CONFIG 9: DETECTION DISABLED
# ============================================================

else:

    with col_video:

        video_placeholder.warning(
            "Kamera dinonaktifkan. Pilih Kamera Browser "
            "atau Upload Gambar untuk memulai deteksi."
        )
