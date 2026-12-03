"""
Respiratory Tracking dari Gerak Bahu (Webcam Live)
Pipeline lengkap dengan 2 metode tracking:
  - Metode A (Klasik): Haar Face -> Auto Shoulder ROI -> CLAHE + Blur -> Shi-Tomasi + Lucas-Kanade Optical Flow
  - Metode B (Pose):   MediaPipe Pose Landmarker (titik 11 & 12) + normalisasi lebar bahu

Kontrol Keyboard:
  [M]     : Ganti metode tracking (Klasik <-> Pose)
  [P]     : Toggle tampilkan perbandingan sinyal Raw vs Preprocessed
  [R]     : Reset buffer sinyal & deteksi ulang ROI bahu
  [Q/ESC] : Keluar
"""

import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options
from scipy import signal as sp_signal


POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
POSE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task")


def ensure_pose_model(model_path: str = POSE_MODEL_PATH) -> str:
    """Unduh model MediaPipe Pose Landmarker (lite) jika belum tersedia secara lokal."""
    if os.path.exists(model_path):
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print(f"[INFO] Mengunduh model Pose Landmarker ke {model_path} ...")
    urllib.request.urlretrieve(POSE_MODEL_URL, model_path)
    print("[INFO] Unduhan model selesai.")
    return model_path


def preprocess_frame_for_classic(bgr_frame: np.ndarray) -> np.ndarray:
    """
    Pre-tracking preprocessing untuk Metode Klasik:
    1. Grayscale: kurangi 3 channel -> 1 channel agar komputasi Optical Flow cepat.
    2. CLAHE: ratakan kontras lokal agar tekstur bahu tetap jelas di cahaya redup/berubah.
    3. Gaussian Blur (5x5): redam noise sensor kamera frekuensi tinggi sebelum gradien LK.
    """
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    return blurred


@dataclass
class TrackingResult:
    signal_value: Optional[float]
    overlay_frame: np.ndarray
    status_text: str


class ClassicalShoulderTracker:
    """
    Metode A (Klasik):
    - Deteksi wajah (Haar Cascade) untuk menempatkan 2 ROI bahu (kiri & kanan) otomatis.
    - Deteksi titik fitur Shi-Tomasi di dalam masing-masing ROI bahu.
    - Lacak pergerakan vertikal antar frame menggunakan Pyramidal Lucas-Kanade Optical Flow.
    - Ambil median perpindahan vertikal (dy) agar tahan outlier, lalu akumulasikan jadi y(t).
    """

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.prev_gray: Optional[np.ndarray] = None
        self.points_left: Optional[np.ndarray] = None
        self.points_right: Optional[np.ndarray] = None
        self.roi_left: Optional[Tuple[int, int, int, int]] = None
        self.roi_right: Optional[Tuple[int, int, int, int]] = None
        self.accumulated_y: float = 0.0
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )

    def reset(self) -> None:
        self.prev_gray = None
        self.points_left = None
        self.points_right = None
        self.roi_left = None
        self.roi_right = None
        self.accumulated_y = 0.0

    def _detect_shoulder_rois(self, gray: np.ndarray) -> bool:
        h_img, w_img = gray.shape
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(70, 70)
        )
        if len(faces) == 0:
            return False

        # Ambil wajah terbesar (paling dekat ke kamera)
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])

        # Proyeksikan ROI di area bahu kiri & kanan (tepat di bawah-samping wajah)
        roi_y1 = min(h_img - 20, int(fy + 1.00 * fh))
        roi_y2 = min(h_img, int(fy + 1.55 * fh))
        roi_w = int(0.65 * fw)

        lx1 = max(0, int(fx - 0.45 * fw))
        lx2 = min(w_img, lx1 + roi_w)
        rx2 = min(w_img, int(fx + 1.45 * fw))
        rx1 = max(0, rx2 - roi_w)

        if roi_y2 - roi_y1 < 20 or lx2 - lx1 < 20 or rx2 - rx1 < 20:
            return False

        self.roi_left = (lx1, roi_y1, lx2 - lx1, roi_y2 - roi_y1)
        self.roi_right = (rx1, roi_y1, rx2 - rx1, roi_y2 - roi_y1)
        self.points_left = self._sample_features(gray, self.roi_left)
        self.points_right = self._sample_features(gray, self.roi_right)
        return self.points_left is not None or self.points_right is not None

    @staticmethod
    def _sample_features(
        gray: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        x, y, w, h = roi
        mask = np.zeros_like(gray)
        mask[y : y + h, x : x + w] = 255
        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=25, qualityLevel=0.05, minDistance=6, mask=mask
        )
        return pts

    @staticmethod
    def _shift_roi(
        roi: Optional[Tuple[int, int, int, int]],
        dx: float,
        dy_img: float,
        img_shape: Tuple[int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        if roi is None:
            return None
        h_img, w_img = img_shape
        x, y, w, h = roi
        nx = max(0, min(w_img - w, int(round(x + dx))))
        ny = max(0, min(h_img - h, int(round(y + dy_img))))
        return (nx, ny, w, h)

    def _track_roi(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray, pts: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float]]]:
        if pts is None or len(pts) == 0:
            return None, None
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts, None, **self.lk_params
        )
        if next_pts is None or status is None:
            return None, None
        valid_mask = status.flatten() == 1
        good_new = next_pts[valid_mask]
        good_old = pts[valid_mask]
        if len(good_new) < 4:
            return None, None

        dx = good_new[:, 0, 0] - good_old[:, 0, 0]
        dy_img = good_new[:, 0, 1] - good_old[:, 0, 1]
        median_dx = float(np.median(dx))
        median_dy_img = float(np.median(dy_img))
        if abs(median_dx) > 8.0 or abs(median_dy_img) > 8.0:
            return good_new.reshape(-1, 1, 2), (0.0, 0.0)
        return good_new.reshape(-1, 1, 2), (median_dx, median_dy_img)

    def process(self, bgr_frame: np.ndarray) -> TrackingResult:
        overlay = bgr_frame.copy()
        curr_gray = preprocess_frame_for_classic(bgr_frame)

        if self.prev_gray is None or (self.points_left is None and self.points_right is None):
            found = self._detect_shoulder_rois(curr_gray)
            self.prev_gray = curr_gray
            status = "ROI bahu terdeteksi" if found else "Wajah tidak terdeteksi - posisikan diri di tengah"
            return TrackingResult(None, overlay, status)

        new_left, delta_left = self._track_roi(self.prev_gray, curr_gray, self.points_left)
        new_right, delta_right = self._track_roi(self.prev_gray, curr_gray, self.points_right)

        # Geser kotak ROI secara dinamis mengikuti pergeseran titik agar tidak tertinggal
        if delta_left is not None:
            self.roi_left = self._shift_roi(self.roi_left, delta_left[0], delta_left[1], curr_gray.shape)
        if delta_right is not None:
            self.roi_right = self._shift_roi(self.roi_right, delta_right[0], delta_right[1], curr_gray.shape)

        # Re-sample titik fitur di dalam ROI yang sudah tergeser jika titik mulai sedikit
        if new_left is None and self.roi_left is not None:
            new_left = self._sample_features(curr_gray, self.roi_left)
        if new_right is None and self.roi_right is not None:
            new_right = self._sample_features(curr_gray, self.roi_right)

        self.points_left = new_left
        self.points_right = new_right
        self.prev_gray = curr_gray

        deltas = [d for d in (delta_left, delta_right) if d is not None]
        if not deltas:
            self.reset()
            return TrackingResult(None, overlay, "Titik hilang, mendeteksi ulang ROI...")

        # dy negatif di gambar = bahu naik -> balik tanda agar naik = sinyal positif
        mean_dy_signal = float(np.mean([-d[1] for d in deltas]))
        self.accumulated_y += mean_dy_signal

        # Visualisasi ROI dan titik fitur
        for roi, color in ((self.roi_left, (0, 200, 255)), (self.roi_right, (0, 200, 255))):
            if roi is not None:
                x, y, w, h = roi
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        for pts in (self.points_left, self.points_right):
            if pts is not None:
                for pt in pts:
                    px, py = int(pt[0, 0]), int(pt[0, 1])
                    cv2.circle(overlay, (px, py), 3, (0, 255, 0), -1)

        return TrackingResult(self.accumulated_y, overlay, "Klasik: Optical Flow LK aktif")


class PoseShoulderTracker:
    """
    Metode B (Pose):
    - MediaPipe Pose Landmarker (titik 11 = bahu kiri, titik 12 = bahu kanan).
    - Sinyal = -(y11 + y12) / 2 yang dinormalisasi terhadap lebar bahu |x11 - x12|
      agar invarian terhadap jarak duduk pengguna dari kamera.
    """

    def __init__(self, model_path: str) -> None:
        options = vision.PoseLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.last_ts_ms = -1
        self.ema_y: Optional[float] = None

    def reset(self) -> None:
        self.ema_y = None

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int) -> TrackingResult:
        overlay = bgr_frame.copy()
        h_img, w_img, _ = overlay.shape

        if timestamp_ms <= self.last_ts_ms:
            timestamp_ms = self.last_ts_ms + 1
        self.last_ts_ms = timestamp_ms

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks:
            return TrackingResult(None, overlay, "Pose tidak terdeteksi - pastikan bahu terlihat")

        landmarks = result.pose_landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        # Cek visibilitas kedua bahu
        if (left_shoulder.visibility or 0) < 0.4 or (right_shoulder.visibility or 0) < 0.4:
            return TrackingResult(None, overlay, "Bahu kurang jelas - mundur sedikit")

        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        if shoulder_width < 0.05:
            return TrackingResult(None, overlay, "Lebar bahu terlalu kecil")

        # Balik tanda y (0 di atas) dan normalisasi terhadap lebar bahu
        raw_y_norm = -((left_shoulder.y + right_shoulder.y) / 2.0) / shoulder_width
        # EMA smoothing untuk meredam jitter landmark frame-ke-frame
        if self.ema_y is None:
            self.ema_y = raw_y_norm
        else:
            self.ema_y = 0.25 * raw_y_norm + 0.75 * self.ema_y
        avg_y_norm = self.ema_y

        # Gambar titik bahu 11 & 12 dan garis penghubung
        lx, ly = int(left_shoulder.x * w_img), int(left_shoulder.y * h_img)
        rx, ry = int(right_shoulder.x * w_img), int(right_shoulder.y * h_img)
        cv2.line(overlay, (lx, ly), (rx, ry), (255, 180, 0), 2)
        cv2.circle(overlay, (lx, ly), 7, (0, 255, 120), -1)
        cv2.circle(overlay, (rx, ry), 7, (0, 255, 120), -1)
        cv2.putText(overlay, "11", (lx + 8, ly - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 1)
        cv2.putText(overlay, "12", (rx + 8, ry - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 1)

        return TrackingResult(avg_y_norm, overlay, "Pose: MediaPipe (11 & 12) aktif")

    def close(self) -> None:
        self.landmarker.close()


@dataclass
class SignalAnalysis:
    t_uniform: np.ndarray
    raw_detrended: np.ndarray
    filtered: np.ndarray
    peak_indices: np.ndarray
    bpm_peaks: Optional[float]
    bpm_fft: Optional[float]
    duration_sec: float
    ready: bool
    has_breathing: bool
    recent_std: float
    min_std: float
    total_breaths: int


class SignalProcessor:
    """
    Pipeline pembersihan sinyal & estimasi laju napas:
    1. Simpan sampel (timestamp, nilai) selama window 30 detik.
    2. Resampling seragam ke 15 Hz (mengatasi fluktuasi FPS webcam).
    3. Detrending linear (buang drift posisi badan).
    4. Band-pass Butterworth orde-3 (0.1 - 0.7 Hz = 6 - 42 napas/menit).
    5. Smoothing moving average pendek (0.33 s = 5 sampel) agar puncak bersih.
    6. Noise floor gating + Estimasi BPM via Peak Detection dan FFT.
    """

    def __init__(
        self,
        window_sec: float = 30.0,
        target_fs: float = 15.0,
        min_ready_sec: float = 12.0,
        min_signal_std: float = 0.004,
    ) -> None:
        self.window_sec = window_sec
        self.target_fs = target_fs
        self.min_ready_sec = min_ready_sec
        self.min_signal_std = min_signal_std
        self.timestamps: deque[float] = deque()
        self.values: deque[float] = deque()
        self.total_breaths: int = 0
        self.last_counted_peak_time: float = -1.0

        # Desain filter Butterworth band-pass 0.1 - 0.7 Hz
        self.sos = sp_signal.butter(
            N=3, Wn=[0.1, 0.7], btype="bandpass", fs=self.target_fs, output="sos"
        )

    def set_noise_floor(self, min_signal_std: float) -> None:
        self.min_signal_std = min_signal_std

    def reset(self) -> None:
        self.timestamps.clear()
        self.values.clear()
        self.total_breaths = 0
        self.last_counted_peak_time = -1.0

    def add_sample(self, t: float, val: float) -> None:
        self.timestamps.append(t)
        self.values.append(val)
        while self.timestamps and (t - self.timestamps[0]) > self.window_sec:
            self.timestamps.popleft()
            self.values.popleft()

    def analyze(self) -> Optional[SignalAnalysis]:
        if len(self.timestamps) < 10:
            return None

        t_arr = np.asarray(self.timestamps, dtype=np.float64)
        v_arr = np.asarray(self.values, dtype=np.float64)
        duration = float(t_arr[-1] - t_arr[0])
        if duration < 2.0:
            return None

        # 1. Resampling ke grid waktu seragam 15 Hz
        n_samples = max(int(duration * self.target_fs), 10)
        t_uniform = np.linspace(t_arr[0], t_arr[-1], n_samples)
        v_uniform = np.interp(t_uniform, t_arr, v_arr)

        # 2. Detrending linear (buang DC offset & drift lambat)
        raw_detrended = sp_signal.detrend(v_uniform, type="linear")

        # 3. Band-pass filter (butuh minimal ~27 sampel untuk sosfiltfilt)
        if len(raw_detrended) > 30:
            filtered = sp_signal.sosfiltfilt(self.sos, raw_detrended)
            # 4. Smoothing moving average 5 sampel (~0.33s)
            kernel = np.ones(5) / 5.0
            filtered = np.convolve(filtered, kernel, mode="same")
        else:
            filtered = raw_detrended.copy()

        ready = duration >= self.min_ready_sec
        sig_std = float(np.std(filtered))
        recent_n = min(len(filtered), int(self.target_fs * 6))
        recent_std = float(np.std(filtered[-recent_n:])) if recent_n > 5 else sig_std
        has_breathing = ready and sig_std >= self.min_signal_std and recent_std >= self.min_signal_std
        bpm_peaks: Optional[float] = None
        bpm_fft: Optional[float] = None
        peak_indices = np.array([], dtype=int)

        if has_breathing:
            # 5a. Peak Detection (min jarak antar puncak = 1 / 0.7 Hz ~= 1.43 s)
            min_dist = int(self.target_fs * 1.4)
            prominence = max(sig_std * 0.6, self.min_signal_std * 0.8)
            peak_indices, _ = sp_signal.find_peaks(
                filtered, distance=min_dist, prominence=prominence
            )
            if len(peak_indices) >= 2:
                peak_times = t_uniform[peak_indices]
                intervals = np.diff(peak_times)
                mean_interval = float(np.median(intervals))
                if mean_interval > 0:
                    bpm_peaks = 60.0 / mean_interval

            # Hitung total napas kumulatif (abaikan puncak < 0.8s dari tepi kanan agar stabil)
            stable_cutoff = t_uniform[-1] - 0.8
            for pt in t_uniform[peak_indices]:
                if pt <= stable_cutoff and pt > (self.last_counted_peak_time + 1.2):
                    self.total_breaths += 1
                    self.last_counted_peak_time = float(pt)

            # 5b. FFT Spectral Peak (dengan Hamming window + zero-padding)
            win = np.hamming(len(filtered))
            padded_len = max(2048, 2 ** int(np.ceil(np.log2(len(filtered) * 4))))
            spectrum = np.abs(np.fft.rfft(filtered * win, n=padded_len))
            freqs = np.fft.rfftfreq(padded_len, d=1.0 / self.target_fs)
            valid_band = (freqs >= 0.1) & (freqs <= 0.7)
            if np.any(valid_band):
                band_freqs = freqs[valid_band]
                band_spec = spectrum[valid_band]
                dom_freq = float(band_freqs[int(np.argmax(band_spec))])
                bpm_fft = dom_freq * 60.0

        return SignalAnalysis(
            t_uniform=t_uniform,
            raw_detrended=raw_detrended,
            filtered=filtered,
            peak_indices=peak_indices,
            bpm_peaks=bpm_peaks,
            bpm_fft=bpm_fft,
            duration_sec=duration,
            ready=ready,
            has_breathing=has_breathing,
            recent_std=recent_std,
            min_std=self.min_signal_std,
            total_breaths=self.total_breaths,
        )


def draw_signal_panel(
    width: int,
    height: int,
    analysis: Optional[SignalAnalysis],
    show_raw: bool,
    method_name: str,
    status_text: str,
    min_plot_scale: float = 0.02,
) -> np.ndarray:
    """Gambar panel grafik sinyal napas real-time dan metrik BPM."""
    panel = np.full((height, width, 3), (24, 24, 30), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 45, 20, 48, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Kotak area grafik
    cv2.rectangle(panel, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (55, 55, 65), 1)
    mid_y = pad_t + plot_h // 2
    cv2.line(panel, (pad_l, mid_y), (pad_l + plot_w, mid_y), (45, 45, 55), 1)

    # Header info
    cv2.putText(
        panel,
        f"Metode: {method_name}  |  {status_text}",
        (15, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 230),
        1,
    )

    if analysis is None or len(analysis.filtered) < 2:
        cv2.putText(
            panel,
            "Mengumpulkan data awal...",
            (pad_l + 20, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (160, 180, 220),
            1,
        )
        return panel

    # Normalisasi skala grafik dengan batas minimum agar jitter kecil tidak membesar jadi gelombang palsu
    ref_arr = analysis.raw_detrended if show_raw else analysis.filtered
    max_abs = max(
        float(np.max(np.abs(ref_arr))),
        float(np.max(np.abs(analysis.filtered))),
        min_plot_scale,
    )

    def to_points(arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        xs = pad_l + (np.arange(n) / max(n - 1, 1) * plot_w).astype(int)
        ys = (mid_y - (arr / max_abs) * (plot_h * 0.42)).astype(int)
        return np.column_stack((xs, ys)).reshape(-1, 1, 2)

    if show_raw:
        pts_raw = to_points(analysis.raw_detrended)
        cv2.polylines(panel, [pts_raw], False, (110, 110, 130), 1, cv2.LINE_AA)

    pts_filt = to_points(analysis.filtered)
    cv2.polylines(panel, [pts_filt], False, (0, 230, 140), 2, cv2.LINE_AA)

    # Gambar titik puncak terdeteksi
    if len(analysis.peak_indices) > 0:
        n = len(analysis.filtered)
        for idx in analysis.peak_indices:
            px = int(pad_l + (idx / max(n - 1, 1)) * plot_w)
            py = int(mid_y - (analysis.filtered[idx] / max_abs) * (plot_h * 0.42))
            cv2.circle(panel, (px, py), 5, (0, 140, 255), -1)

    # Tampilkan hasil BPM atau status pengumpulan data
    if not analysis.ready:
        bpm_str = f"Mengumpulkan data ({analysis.duration_sec:.1f}s / 12.0s)..."
        bpm_color = (0, 200, 255)
    elif not analysis.has_breathing:
        bpm_str = "Diam / napas tidak terdeteksi (amplitudo di bawah ambang noise)"
        bpm_color = (140, 180, 255)
    else:
        p_txt = f"{analysis.bpm_peaks:.1f}" if analysis.bpm_peaks else "--"
        f_txt = f"{analysis.bpm_fft:.1f}" if analysis.bpm_fft else "--"
        bpm_str = f"Laju Napas -> Peak: {p_txt} BPM  |  FFT: {f_txt} BPM  (window {analysis.duration_sec:.0f}s)"
        bpm_color = (0, 255, 160)

    cv2.putText(panel, bpm_str, (pad_l, pad_t - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bpm_color, 2)

    legend = (
        f"Hijau: Preprocessed (0.1-0.7 Hz)  |  std(6s): {analysis.recent_std:.4f} (ambang: {analysis.min_std:.4f})"
        + ("  |  Abu: Raw" if show_raw else "")
    )
    cv2.putText(panel, legend, (pad_l, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 180), 1)
    return panel


def main() -> None:
    model_path = ensure_pose_model()
    classical_tracker = ClassicalShoulderTracker()
    pose_tracker = PoseShoulderTracker(model_path)
    processor = SignalProcessor(window_sec=30.0, target_fs=15.0, min_ready_sec=12.0, min_signal_std=0.006)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam tidak dapat dibuka. Pastikan kamera terhubung dan tidak dipakai aplikasi lain.")

    mode = "POSE"  # Mulai dengan Metode B (POSE) atau "KLASIK"
    show_raw = True
    start_time = time.perf_counter()
    prev_frame_time = start_time
    fps = 0.0
    last_analysis: Optional[SignalAnalysis] = None
    last_analysis_time = 0.0

    window_name = "Tugas 3 - Respiratory Tracking (Bahu)"
    print("[INFO] Aplikasi berjalan. Tekan [M] ganti metode, [P] toggle raw signal, [R] reset, [Q] keluar.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # Mirror agar natural seperti cermin
            now = time.perf_counter()
            dt = now - prev_frame_time
            prev_frame_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)
            ts_ms = int((now - start_time) * 1000)

            if mode == "KLASIK":
                res = classical_tracker.process(frame)
                method_label = "A - Klasik (Optical Flow LK)"
            else:
                res = pose_tracker.process(frame, ts_ms)
                method_label = "B - Pose (MediaPipe 11 & 12)"

            if res.signal_value is not None:
                processor.add_sample(now, res.signal_value)

            # Perbarui analisis sinyal setiap ~0.25 detik agar CPU ringan
            if (now - last_analysis_time) >= 0.25:
                last_analysis = processor.analyze()
                last_analysis_time = now

            # Petunjuk singkat di layar video
            overlay = res.overlay_frame
            h, w, _ = overlay.shape
            cv2.rectangle(overlay, (0, 0), (w, 56), (18, 18, 24), -1)
            cv2.putText(
                overlay,
                "Duduk tegak ~50-80 cm, kedua bahu terlihat jelas di kamera.",
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
            )
            cv2.putText(
                overlay,
                "[M] Ganti Metode  |  [P] Raw vs Filtered  |  [R] Reset  |  [Q] Keluar",
                (12, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (160, 210, 255),
                1,
            )

            # Badge FPS & Total Napas di pojok kanan bawah area video
            breath_count = last_analysis.total_breaths if last_analysis is not None else 0
            badge_text = f"FPS: {fps:.1f}  |  Total Napas: {breath_count}"
            cv2.rectangle(overlay, (w - 275, 62), (w - 10, 94), (18, 18, 24), -1)
            cv2.putText(
                overlay,
                badge_text,
                (w - 265, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 180),
                2,
            )

            panel = draw_signal_panel(
                width=w,
                height=210,
                analysis=last_analysis,
                show_raw=show_raw,
                method_name=method_label,
                status_text=res.status_text,
                min_plot_scale=0.02 if mode == "POSE" else 1.5,
            )
            combined = np.vstack([overlay, panel])
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                mode = "KLASIK" if mode == "POSE" else "POSE"
                pose_tracker.reset()
                classical_tracker.reset()
                processor.reset()
                processor.set_noise_floor(0.006 if mode == "POSE" else 0.35)
                last_analysis = None
            elif key in (ord("p"), ord("P")):
                show_raw = not show_raw
            elif key in (ord("r"), ord("R")):
                classical_tracker.reset()
                processor.reset()
                last_analysis = None
    finally:
        cap.release()
        pose_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
