# Proyek Akhir Big Data — Klasifikasi Kualitas Udara Indonesia (OpenAQ v3 + HDFS + Spark MLlib + MongoDB)

Implementasi end-to-end pemrosesan Big Data untuk analisis dan prediksi klasifikasi kualitas udara jam berikutnya (*Next-Hour Binary Classification*) di Indonesia menggunakan **OpenAQ API v3**, **HDFS**, **Apache Spark (SQL, DataFrame API, MLlib `LinearSVC`)**, dan **MongoDB**.

## Arsitektur Sistem

`OpenAQ API v3 (Indonesia)` → `JSONL Mentah + Metadata` → `HDFS (namenode/datanode)` → `Apache Spark Preprocessing (Long-to-Wide Parquet)` → `4 Analisis Eksploratif (Spark SQL)` → `Spark MLlib LinearSVC (Bebas Data Leakage)` → `Benchmark Skala (25%/50%/100%)` → `MongoDB (Spark Connector + PyMongo)`

## Prasyarat & Konfigurasi

1. Salin `.env.example` menjadi `.env` dan isi `OPENAQ_API_KEY` valid dari OpenAQ Explorer:
   ```bash
   cp .env.example .env
   ```
2. Seluruh parameter pipeline (rentang tanggal, batas fisik sensor, ambang batas PM2.5 `35.4 µg/m³`, fitur lag, split kronologis 80/20, dan skala benchmark) terpusat pada `config/settings.yaml`.

## Cara Menjalankan (via `Makefile` & `uv`)

Lihat seluruh target yang tersedia:
```bash
make help
```

### 1. Setup Environment Python Lokal (`uv`) & Cluster Docker
```bash
make sync
make up-build
```
Antarmuka Web UI yang tersedia untuk dokumentasi/screenshot:
- **HDFS NameNode UI:** `http://localhost:9870`
- **Spark Master UI:** `http://localhost:8080`
- **Spark Worker UI:** `http://localhost:8081`

### 2. Tarik Data Asli Indonesia dari OpenAQ API v3 (>50.000 baris mentah)
```bash
make ingest
```
*(Atau `make ingest-docker` untuk menjalankan dari dalam container `spark-master`).*
Output mentah tersimpan di `data/raw/openaq_indonesia_hourly.jsonl` beserta dokumentasi sumber & lisensi di `data/raw/ingestion_metadata.json`.

### 3. Jalankan Seluruh Pipeline End-to-End (HDFS → Spark → MLlib → Benchmark → MongoDB)
```bash
make pipeline
```

Atau jalankan per tahap jika ingin mengambil tangkapan layar terpisah untuk artikel ilmiah:
```bash
make hdfs
make verify-hdfs
make preprocess
make analytics
make ml
make benchmark
make nosql
```

## Artefak Audit untuk Artikel Ilmiah (`outputs/`)
- `data/raw/ingestion_metadata.json` — Endpoint, rentang tanggal, jumlah baris, provider, dan lisensi OpenAQ.
- `outputs/hdfs/` — Output `hdfs dfs -ls/-du/-count` & audit skema baca Spark dari `hdfs://`.
- `outputs/processing/` — Statistik baris awal, null, duplikasi, anomali sensor, dan hasil pivot.
- `outputs/analytics/` — CSV & JSON dari 4 analisis eksploratif (profil lokasi, pola jam/akhir pekan, pelanggaran ambang batas WHO/EPA/KLHK, korelasi).
- `outputs/ml/` — Metrik `LinearSVC` vs baseline persistensi, *confusion matrix*, koefisien fitur, dan sampel prediksi.
- `outputs/benchmark/` — Tabel waktu eksekusi & skor evaluasi pada skala 25%, 50%, dan 100%.
- `outputs/nosql/` — Bukti operasi tulis (Spark MongoDB Connector) & baca/query (Spark & PyMongo).
