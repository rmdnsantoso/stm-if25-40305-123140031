# Tugas 3: Respiratory Tracking dari Gerak Bahu

Aplikasi webcam *live* untuk melacak gerakan vertikal bahu saat bernapas, membersihkan sinyal dengan *pipeline* pemrosesan sinyal digital, dan menghitung laju napas (napas per menit / BPM) secara *real-time* menggunakan dua metode (**Klasik** vs **Pose**).

- **URL Aplikasi Live**: https://stm-repiratorytracking-123140031.vercel.app/
- **Video Demo (1–3 menit)**: https://youtu.be/ZNvMgHUHkhY
- **Privasi**: Seluruh pemrosesan frame webcam pada versi web berjalan **100% secara lokal di browser** (WebAssembly/JS). Tidak ada video atau gambar yang disimpan maupun dikirim ke server.

---

## Cara Pakai (Aplikasi Web)
1. Buka URL aplikasi di browser (bisa di mode Incognito, tanpa login).
2. Klik **Mulai Kamera** dan izinkan akses webcam.
3. Duduk tegak sekitar **50–80 cm** dari kamera dengan pencahayaan cukup hingga **kedua bahu terlihat jelas**.
4. Tunggu sekitar **12 detik** hingga jendela data awal terkumpul, lalu amati grafik sinyal dan angka **Laju Napas (Peak & FFT)** serta **Total Napas**.
5. Gunakan tombol **Metode B: Pose** dan **Metode A: Klasik** untuk membandingkan kedua metode secara langsung.

### Menjalankan Secara Lokal
- **Versi Web**:
  ```bash
  python -m http.server 8000
  ```
  Lalu buka `http://localhost:8000` di browser.
- **Versi Desktop Python (`main.py`)**:
  ```bash
  pip install opencv-contrib-python mediapipe scipy numpy
  python main.py
  ```
  Kontrol keyboard: `[M]` ganti metode, `[P]` toggle raw vs filtered, `[R]` reset sinyal/ROI, `[Q]` keluar.

---

## Rancangan Pipeline

```mermaid
flowchart TD
    A["Webcam Live + Timestamp t"] --> B{"Pilih Metode"}
    B -->|"Metode A: Klasik"| C1["Grayscale → CLAHE → Gaussian Blur 5×5"]
    C1 --> C2["Auto-ROI Bahu (Haar Face) + Shift Dinamis"]
    C2 --> C3["Shi-Tomasi Corners + Optical Flow Lucas-Kanade"]
    C3 --> C4["Median dy → Akumulasi y(t)"]
    B -->|"Metode B: Pose"| D1["MediaPipe Pose Landmarker (Titik 11 & 12)"]
    D1 --> D2["Rata-rata -(y11+y12)/2 ÷ Lebar Bahu + EMA (α=0.25)"]
    C4 --> E["Sliding Window 30s → Uniform Resampling (15 Hz)"]
    D2 --> E
    E --> F["Linear Detrending"]
    F --> G["Band-pass Butterworth (0.1 – 0.7 Hz)"]
    G --> H["Moving Average Smoothing (5 sampel)"]
    H --> I["Noise Floor Gating (std 6s & 30s)"]
    I --> J["Estimasi Laju: Peak Detection & FFT"]
```

### Alasan Setiap Langkah (dan Dampak Jika Dibuang)
1. **Timestamp per Frame + Uniform Resampling (`15 Hz`)**
   - *Alasan*: FPS webcam berfluktuasi tergantung cahaya dan beban CPU.
   - *Jika dibuang*: Filter digital dan FFT mengasumsikan jarak antar-sampel konstan sehingga estimasi BPM meleset.
2. **Pre-tracking (Grayscale → CLAHE → Gaussian Blur) pada Metode Klasik**
   - *Alasan*: CLAHE menormalkan kontras lokal di area bahu saat cahaya redup, sedangkan Gaussian Blur meredam *noise* sensor kamera sebelum gradien Lucas-Kanade dihitung.
   - *Jika dibuang*: Titik fitur mudah lepas saat cahaya berubah atau bergetar akibat *high-frequency pixel noise*.
3. **Median `dy` (Klasik) & Normalisasi Lebar Bahu (Pose)**
   - *Alasan*: Median tahan terhadap 1–2 titik fitur yang meleset (*outlier*); normalisasi lebar bahu menjaga amplitudo sinyal konsisten meski jarak duduk ke kamera berubah.
   - *Jika dibuang*: Satu titik liar dapat merusak sinyal (Klasik), atau sinyal membesar/mengecil drastis saat pengguna maju/mundur (Pose).
4. **Linear Detrending**
   - *Alasan*: Membuang *slow drift* saat tubuh perlahan condong ke depan/belakang.
   - *Jika dibuang*: Gelombang napas yang kecil tenggelam di atas garis tren yang miring.
5. **Band-pass Filter (`0.1 – 0.7 Hz`)**
   - *Alasan*: Napas manusia berada pada kisaran ~6–42 napas/menit (`0.1 – 0.7 Hz`). Frekuensi di bawah `0.1 Hz` adalah gerak postur lambat, dan di atas `0.7 Hz` adalah getaran/*jitter*.
   - *Jika dibuang*: *Noise* frekuensi tinggi memicu deteksi puncak palsu (*false peaks*).
6. **Moving Average Ringan + Noise Floor Gating (`std 6s & 30s`)**
   - *Alasan*: Menghaluskan puncak gelombang dan mencegah aplikasi menghitung napas palsu saat pengguna diam/menahan napas (terutama karena *landmark jitter* pada MediaPipe).

---

## Parameter Penting

| Parameter | Nilai | Alasan Pemilihan |
| :--- | :--- | :--- |
| `window_sec` | `30.0 s` | Cukup panjang untuk memuat 5–10 siklus napas sehingga resolusi FFT dan median interval stabil. |
| `target_fs` | `15.0 Hz` | Jauh di atas batas Nyquist untuk frekuensi napas maksimal (`0.7 Hz` → min `1.4 Hz`) namun ringan di CPU/browser. |
| `min_ready_sec` | `12.0 s` | Durasi minimal pengumpulan data awal agar jendela analisis dan filter stabil sebelum menghitung BPM. |
| Band-pass `Wn` | `0.1 – 0.7 Hz` | Rentang fisiologis napas manusia (6–42 BPM). |
| Moving Average | `5 sampel` | Meredam riak halus sisa band-pass sebelum deteksi puncak. |
| `min_dist` Peak | `1.4 s` | Mencegah dua puncak terdeteksi terlalu berdekatan (> 42 BPM). |
| `prominence` Peak | `max(std × 0.75, minStd × 1.1)` (Web) / `max(std × 0.6, minStd × 0.8)` (Desktop) | Memastikan hanya puncak napas signifikan yang dihitung, bukan fluktuasi kecil. |
| `min_signal_std` | `0.0085` (Pose Web) / `0.006` (Pose Desktop) / `0.35` (Klasik) | Membedakan gerak napas nyata dari *jitter* saat pengguna diam. |
| `EMA α` (Pose) | `0.25` | Menghaluskan *jitter* landmark MediaPipe secara *real-time* tanpa *lag* berlebih. |

---

## Bukti Preprocessing (Sebelum vs Sesudah)

![Perbandingan Sinyal Sebelum dan Sesudah Preprocessing](img/preprocessing_comparison.png)

- **Sebelum Preprocessing**: Sinyal mentah tercampur dengan *drift* linier (kemiringan) dan *noise* frekuensi tinggi sehingga puncak napas sulit dibedakan.
- **Sesudah Preprocessing**: *Drift* dan *noise* hilang, menyisakan gelombang sinusoid napas yang bersih sehingga deteksi puncak (`14.96 BPM`) dan spektrum FFT (`14.94 BPM`) mendekati laju sebenarnya (`15.0 BPM`).

---

## Hasil Uji Mandiri (1 Menit Manual vs Aplikasi)

Pengukuran dilakukan pada kondisi napas normal: hitungan manual dengan stopwatch selama 60 detik, dibandingkan dengan angka yang tampil di aplikasi pada detik yang sama.

| Metode | Manual (1 menit) | App - Peak (BPM) | App - FFT (BPM) | Galat Absolut | Keterangan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A - Klasik | 17 | 16,3 | 16,3 | 0,7 | Galat 4,1 persen, kedua estimator sepakat |
| B - Pose | 18 | 6,5 | 7,9 | 11,5 | Galat 63,9 persen, `TOTAL NAPAS` mencatat 21 siklus |

### Penjelasan Hasil Perbandingan

Metode A terverifikasi: hitungan manual 17 napas/menit, aplikasi menampilkan 16,3 pada Peak maupun FFT, sehingga galatnya 0,7 napas/menit atau 4,1 persen. Penghitung `TOTAL NAPAS` juga mencatat 17 siklus, sama dengan hitungan manual, sehingga tidak ada gerakan bukan-napas yang ikut terhitung.

Metode B meleset jauh: hitungan manual 18 napas/menit, aplikasi menampilkan 6,5 pada Peak dan 7,9 pada FFT, sehingga galatnya 11,5 napas/menit atau 63,9 persen. Rasio 18 dibagi 6,5 adalah 2,8, artinya satu puncak yang terdeteksi mewakili sekitar tiga tarikan napas sebenarnya. Penyebabnya adalah ambang prominence yang dihitung dari amplitudo gerakan itu sendiri, `max(0,0427 × 0,75; 0,0085 × 1,1)` = `0,0320`, sehingga napas dengan amplitudo kecil gagal lolos dan hanya sebagian puncak yang terhitung.

Ketidaksesuaian `TOTAL NAPAS` dengan laju juga terjelaskan: penghitung kumulatif mencatat 21 siklus, 3 di antaranya gerakan bukan napas, sedangkan angka 6,5 hanya berasal dari jendela terakhir yang memakai ambang lebih tinggi. Karena ambangnya berubah mengikuti amplitudo, penghitung dan laju bisa tidak sepakat pada sesi yang sama.

Perbandingan akhir: galat Metode A 0,7 napas/menit, galat Metode B 11,5 napas/menit, sehingga galat Metode B sekitar 16 kali lebih besar pada sesi ini. Kondisi napas pelan dan cepat belum diukur pada kedua metode.

---

## Kesimpulan & Keterbatasan

### Perbandingan Metode & Preprocessing Terbaik
- **Metode A (Klasik - Lucas-Kanade Optical Flow)** sangat stabil dan tenang saat pengguna diam (minim *jitter* palsu) serta ringan di CPU, tetapi bergantung pada tekstur pakaian dan bisa terganggu jika ada tangan/objek melintas di dalam kotak ROI.
- **Metode B (Pose - MediaPipe 11 & 12)** paham anatomi bahu secara semantik sehingga tahan terhadap baju polos dan tangan yang melintas, namun model `lite` memiliki *landmark jitter* bawaan saat diam sehingga membutuhkan *EMA smoothing* dan *noise floor gating*.
- **Preprocessing terbaik**: Kombinasi **Linear Detrending → Band-pass Filter (`0.1 – 0.7 Hz`) → Moving Average (5 sampel)** terbukti paling efektif membersihkan *drift* dan *jitter* untuk kedua metode.

### Keterbatasan
1. Gerakan tubuh besar (berdiri, menoleh drastis, atau mengayunkan tangan ke bahu) tetap mengganggu sinyal sesaat selama beberapa detik di dalam jendela geser.
2. Pada pencahayaan sangat gelap, deteksi fitur klasik maupun akurasi landmark pose menurun.

---

## Bagian yang Dibantu AI
- Penulisan boilerplate UI web (`index.html`, `style.css`), integrasi API `MediaPipe Tasks Vision` & `OpenCV.js`, implementasi filter IIR/FFT di JavaScript & Python, serta pembuatan grafik bukti preprocessing.
- Rancangan arsitektur pipeline, pemilihan parameter, pengujian mandiri, dan analisis perbandingan metode dirancang dan diverifikasi oleh mahasiswa.
