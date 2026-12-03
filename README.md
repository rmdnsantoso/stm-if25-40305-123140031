# 🎓 IF25-40305: Sistem Teknologi Multimedia (STM)
**Program Studi Teknik Informatika — Fakultas Teknologi Industri**  
**Institut Teknologi Sumatera (ITERA)**

Repositori ini merupakan dokumentasi terpusat untuk seluruh pengerjaan tugas, eksperimen praktikum (*hands-on*), serta analisis mandiri pada mata kuliah **Sistem Teknologi Multimedia (IF25-40305)**.

---

## 👨‍🏫 Informasi Identitas

| Kategori | Keterangan |
| :--- | :--- |
| **Mata Kuliah** | Sistem Teknologi Multimedia (STM) |
| **Kode Mata Kuliah** | IF25-40305 |
| **Dosen Pengampu** | **Martin Clinton Toshima Manullang, S.T., M.T., Ph.D.** |
| **Nama Mahasiswa** | Muhammad Romadhon S |
| **NIM** | 123140031 |
| **Institusi** | Institut Teknologi Sumatera (ITERA) |

---

## 📚 Daftar Tugas yang Ada di Repository

Berikut adalah daftar direktori tugas yang terdapat di dalam repositori ini (klik pada tautan folder untuk melihat kode *notebook* dan laporan analisis masing-masing tugas):

| No | Nama Tugas / Modul | Direktori | Topik & Fokus Pembahasan | Status |
| :-: | :--- | :--- | :--- | :-: |
| 2 | **Tugas 2 — Analisis Sinyal Suara & Noise Statis** | [`./02_audio_noise_statis`](./02_audio_noise_statis) | Akuisisi audio, Visualisasi 4 Dimensi (Waveform, FFT dBFS, STFT, Mel-Spektrogram), serta Eksperimen Resampling & Pembuktian Aliasing. | ✅ Selesai |
| 3 | **Tugas 3 — Respiratory Tracking dari Gerak Bahu** | [`./03_respiratory_tracking`](./03_respiratory_tracking) | Pelacakan gerak bahu *real-time* dari webcam (Klasik Optical Flow vs MediaPipe Pose), *pipeline* DSP, serta estimasi laju napas (Peak & FFT) versi Web & Desktop. | ✅ Selesai |

---

## 🔍 Ringkasan Tugas yang Telah Dikerjakan

### 📌 [Tugas 2: Analisis Sinyal Suara & Noise Statis](./02_audio_noise_statis)
Menganalisis rekaman suara pembacaan berita (`audio_original.wav`, 48.000 Hz, durasi 23,20 detik) yang direkam menggunakan *smartphone* Xiaomi Redmi Note 10s pada jarak $\pm 0,15\text{ m}$ di depan sumber *noise* statis (kipas angin):
* **Akuisisi & Ekstraksi Metadata:** Perekaman menghasilkan rentang amplitudo `-0,4606` hingga `0,5250` dengan puncak absolut `-5,60 dBFS` (bebas dari distorsi *clipping*).
* **Visualisasi Audio 4 Dimensi:**
  * **Waveform:** Memisahkan segmen vokal aktif (`82,9%`) dan segmen hening/*noise floor* (`17,1%`) menggunakan ambang energi `3,9 dB`.
  * **Spektrum FFT (dBFS):** Mengidentifikasi frekuensi dominan *noise* statis kipas angin pada **$\approx 117\text{ Hz}$** (`-38 dBFS`) dan pita vokal utama pada **80 Hz – 3.500 Hz**.
  * **Spektrogram STFT:** Memetakan *noise* statis sebagai garis horizontal konstan di `117 Hz` sepanjang waktu dan vokal sebagai struktur harmonik vertikal yang dinamis.
  * **Mel-Spektrogram:** Memetakan frekuensi fisik ke skala perseptual Mel (`128 bin Mel`) sehingga struktur *formants* vokal terlihat jauh lebih padat dan jelas sesuai kepekaan telinga manusia.
* **Eksperimen Resampling & Aliasing ($48\text{ kHz} \rightarrow 8\text{ kHz}$):** Membuktikan munculnya pantulan frekuensi palsu (*aliasing*) pada metode *Naive Decimation* (`y[::6]`) di rentang `2.000 – 4.000 Hz`, serta membuktikan efektivitas peredaman *aliasing* menggunakan filter *Low-Pass* pada `scipy.signal.resample_poly`.

### 📌 [Tugas 3: Respiratory Tracking dari Gerak Bahu](./03_respiratory_tracking)
**🌐 Aplikasi Web Live:** [https://stm-repiratorytracking-123140031.vercel.app/](https://stm-repiratorytracking-123140031.vercel.app/)

Aplikasi webcam *live* untuk melacak gerakan vertikal bahu saat bernapas, membersihkan sinyal dengan *pipeline* pemrosesan sinyal digital (DSP), dan menghitung laju napas (BPM) secara *real-time*:
* **Dua Metode Pelacakan Bahu:**
  * **Metode A (Klasik — Optical Flow):** Pra-pemrosesan *Grayscale → CLAHE → Gaussian Blur 5×5*, penentuan *Auto-ROI* bahu berbasis deteksi wajah *Haar Cascade*, ekstraksi fitur *Shi-Tomasi*, serta pelacakan gerak vertikal (*median `dy`*) dengan *Pyramidal Lucas-Kanade Optical Flow*.
  * **Metode B (Pose — MediaPipe):** Deteksi *landmark* bahu kiri dan kanan (titik `11` & `12`) menggunakan *MediaPipe Pose Landmarker (lite)*, normalisasi terhadap lebar bahu, dan *EMA smoothing* ($\alpha = 0{,}25$).
* **Pipeline Pemrosesan Sinyal Digital:** *Sliding window* `30,0 s` dengan *uniform resampling* (`15,0 Hz`), *linear detrending*, *band-pass filter* Butterworth (`0,1 – 0,7 Hz` / `6 – 42 BPM`), *moving average* (`5` sampel), serta *noise floor gating* (`std` 6 detik & 30 detik).
* **Estimasi Laju Napas & Implementasi:** Estimasi BPM dihitung secara paralel menggunakan *Peak Detection* (`min_dist = 1,4 s`) dan spektrum *FFT*, tersedia dalam versi **Web** (berjalan 100% lokal di browser via WebAssembly/JS) maupun versi **Desktop Python** (`main.py`).

---

## 📂 Struktur Direktori Repositori

```text
📦 IF25-40305-Sistem-Teknologi-Multimedia
 ┣ 📂 02_audio_noise_statis/             # Direktori Tugas 2: Analisis Audio & Noise Statis
 ┃ ┣ 📜 tugas_audio_noise_statis.ipynb   # Jupyter Notebook utama Tugas 2
 ┃ ┣ 📜 tugas_audio_noise_statis.html    # Hasil ekspor HTML
 ┃ ┣ 📜 tugas_audio_noise_statis.pdf     # Hasil ekspor PDF
 ┃ ┣ 🔊 audio_original.wav               # Rekaman suara asli (48 kHz)
 ┃ ┣ 🔊 audio_downsampled_naive.wav      # Audio hasil Naive Decimation (8 kHz)
 ┃ ┣ 🔊 audio_downsampled_clean.wav      # Audio hasil Resample Poly berfilter (8 kHz)
 ┃ ┗ 📜 README.md                        # Dokumentasi khusus Tugas 2
 ┣ 📂 03_respiratory_tracking/           # Direktori Tugas 3: Respiratory Tracking dari Gerak Bahu
 ┃ ┣ 📜 index.html                       # Antarmuka aplikasi web
 ┃ ┣ 📜 app.js                           # Logika tracking & DSP di browser (MediaPipe/OpenCV.js)
 ┃ ┣ 📜 style.css                        # Styling antarmuka web
 ┃ ┣ 📜 main.py                          # Versi desktop Python (OpenCV, MediaPipe, SciPy)
 ┃ ┣ 📂 img/                             # Gambar perbandingan sinyal preprocessing
 ┃ ┣ 📂 models/                          # Model Haar Cascade & MediaPipe Pose Landmarker
 ┃ ┗ 📜 README.md                        # Dokumentasi khusus Tugas 3
 ┗ 📜 README.md                          # Dokumentasi utama repositori (berkas ini)
```

---

## 🛠️ Persiapan Lingkungan & Instalasi

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/rmdnsantoso/stm-if25-40305-123140031.git
   cd stm-if25-40305-123140031
   ```

2. **Menjalankan Tugas 2 (Jupyter Notebook):**
   ```bash
   pip install numpy matplotlib scipy librosa soundfile ipython jupyter
   jupyter notebook
   ```
   Buka `02_audio_noise_statis/tugas_audio_noise_statis.ipynb`, lalu jalankan seluruh sel kode (*Run All*).

3. **Menjalankan Tugas 3 (Web & Desktop):**
   - **Versi Web (lokal):**
     ```bash
     cd 03_respiratory_tracking
     python -m http.server 8000
     ```
     Lalu buka `http://localhost:8000` di browser.
   - **Versi Desktop Python:**
     ```bash
     cd 03_respiratory_tracking
     pip install opencv-contrib-python mediapipe scipy numpy
     python main.py
     ```

---
*Disusun oleh **Muhammad Romadhon S (123140031)** — Teknik Informatika ITERA.*
