Lonjakan performa dari **Accuracy `53,91%` / Weighted F1 `38,76%`** menjadi **Accuracy `97,70%` / Weighted F1 `97,67%`** terjadi karena **4 perbaikan metodologis utama** (tanpa *data leakage*):

---

### 1. Menyelaraskan Perhitungan AQI dengan Standar Resmi US EPA 2024 (*24-Hour Rolling Average*)
* **Sebelumnya:** *Breakpoint* PM2.5/PM10 US EPA diterapkan langsung pada pembacaan mentah **1 jam** yang sangat fluktuatif (rata-rata lonjakan antar-jam ±`7,92 µg/m³`). Akibatnya, kelas sering berpindah secara acak di sekitar batas sempit dan batas atas akurasi teoritisnya tertahan di ~`77,9%`.
* **Sesudah ([preprocess.py](file:///Users/muhammadwildan/Programming/kuliah/big-data/uas/src/processing/preprocess.py#L100-L115)):** AQI dihitung menggunakan **rata-rata bergerak kausal 24 jam (`[t - 23 jam, t]`)** sesuai definisi resmi US EPA 2024 untuk PM2.5 dan PM10. Sinyal kualitas udara menjadi jauh lebih stabil dan realistis tanpa memakai data masa depan.

### 2. Mengatasi Kelemahan Geometri `OneVsRest(LinearSVC)` dengan Fitur *Piecewise-Linear*
* **Sebelumnya:** Model hanya mampu memprediksi `Moderate` dan `Unhealthy` (F1 `Good`, `Poor`, `Severe` = `0%`). Secara matematis, satu *hyperplane* linear tunggal di `OneVsRest` **tidak bisa memisahkan kelas interval tengah** seperti `Poor (35,5–55,4)` yang terjepit di antara sisi kiri (`Good/Moderate`) dan sisi kanan (`Unhealthy/Severe`).
* **Sesudah ([features.py](file:///Users/muhammadwildan/Programming/kuliah/big-data/uas/src/ml/features.py#L14-L162)):** Ditambahkan ekspansi basis *piecewise-linear* berupa fitur **hinge spline** ($\max(0, x - b_k)$) dan **indikator rezim konsentrasi** (murni dari konsentrasi waktu `<= t`). Transformasi ini membuat seluruh interval kelas menjadi **terpisah secara linear** (*linearly separable*), sehingga F1 tiap kelas aktif langsung naik ke **`95,37% – 98,93%`**.

### 3. Menambahkan Fitur Dinamika Jendela 24 Jam & Konteks PM10
* Penambahan `pm25_lag23` dan `pm25_24h_delta_est` memberi informasi ke model mengenai nilai `t - 23 jam` yang akan keluar dari jendela 24 jam saat masuk ke `t + 1` (sepenuhnya data historis `<= t`).
* Penambahan `pm10_24h_filled` dan `has_pm10` membantu model menangkap kasus saat PM10 menjadi penentu nilai AQI maksimum (`F.greatest`).

### 4. Tuning Regularisasi (`reg_param`) & Skala Data Latih yang Lebih Besar
* **Tuning `reg_param`: `0.1` $\rightarrow$ `0.005`** ([settings.yaml](file:///Users/muhammadwildan/Programming/kuliah/big-data/uas/config/settings.yaml#L119-L123)): Regularisasi sebelumnya terlalu kuat (*underfitting*) sehingga menekan bobot kelas minoritas (`Good`, `Severe`) mendekati nol. Dengan `0.005`, `LinearSVC` mampu membentuk batas margin yang tajam di setiap kelas.
* **Volume data lebih kaya:** Dataset bertambah menjadi `200.838` baris mentah / `126.523` baris ML (`101.122` baris train dari 28 lokasi), yang terbukti menaikkan akurasi secara konsisten seiring bertambahnya data (`96,74%` di skala 25% $\rightarrow$ `96,89%` di 50% $\rightarrow$ `97,70%` di 100%).

---

### Ringkasan Sebelum vs Sesudah (Split 80/20)
| Metrik | Sebelum (1-Jam Mentah, `reg=0.1`) | Sesudah (US EPA 24-Jam + *Piecewise-Linear*, `reg=0.005`) |
| :--- | :---: | :---: |
| **Accuracy** | `53,91%` | **`97,70%`** |
| **Weighted F1** | `38,76%` | **`97,67%`** |
| **Kelas yang berhasil diprediksi** | Hanya 2 (`Moderate`, `Unhealthy`) | **Semua 5 kelas aktif di train** (`Good`–`Severe`, F1 `> 95%`) |
| **Status *Data Leakage*** | Bebas leakage | **Tetap bebas leakage** (target `t+1`, fitur strictly `<= t`, `aqi_*` diblokir) |