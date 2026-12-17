
import av
import threading

from detector import load_yolo_model, analisis_frame


# ============================================================
# DETECTION STATISTICS
# ============================================================

class DetectionStats:

    def __init__(self):
        self.lock = threading.Lock()

        self.data = {
            "safety_score": 100.0,
            "total_pelanggaran": 0,
            "daftar_pelanggaran": []
        }

    def update(self, safety_score, total_pelanggaran, daftar):

        with self.lock:
            self.data = {
                "safety_score": safety_score,
                "total_pelanggaran": total_pelanggaran,
                "daftar_pelanggaran": list(daftar)
            }

    def get(self):

        with self.lock:
            return self.data.copy()


# ============================================================
# VIDEO FRAME CALLBACK
# ============================================================

def create_video_frame_callback(stats):

    # Model dimuat sebelum callback berjalan
    model = load_yolo_model()

    def video_frame_callback(frame: av.VideoFrame):

        # 1. Konversi frame WebRTC
        img = frame.to_ndarray(format="bgr24")

        # 2. Jalankan deteksi YOLO
        annotated_frame, safety_score, total_pelanggaran, daftar = (
            analisis_frame(img, model)
        )

        # 3. Simpan statistik untuk dashboard
        stats.update(
            safety_score,
            total_pelanggaran,
            daftar
        )

        # 4. Kembalikan frame hasil deteksi
        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

    return video_frame_callback
