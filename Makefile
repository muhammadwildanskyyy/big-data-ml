SHELL := /usr/bin/env bash
export PATH := /usr/local/bin:/opt/homebrew/bin:/Applications/Docker.app/Contents/Resources/bin:$(PATH)

UV := uv
COMPOSE := docker compose
SPARK_SUBMIT := docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 512m

.DEFAULT_GOAL := help

.PHONY: help sync lock export-reqs check up up-build down ps logs ingest ingest-docker hdfs verify-hdfs preprocess analytics ml split-exp benchmark nosql pipeline all clean

help: ## Tampilkan daftar perintah Make yang tersedia
	@echo "======================================================================"
	@echo " Big Data Kualitas Udara Indonesia (uv + Docker + HDFS + Spark)"
	@echo "======================================================================"
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Buat/sinkronkan virtual environment lokal dengan uv (pyproject.toml)
	$(UV) sync

lock: ## Perbarui uv.lock tanpa mengubah environment aktif
	$(UV) lock

export-reqs: ## Ekspor dependensi runtime ke requirements.txt untuk image Docker Spark
	$(UV) export --no-hashes --no-emit-project -o requirements.txt

check: ## Validasi kompilasi seluruh modul Python via uv
	$(UV) run python -m compileall -q src

up: ## Nyalakan cluster Docker (HDFS, Spark, MongoDB)
	$(COMPOSE) up -d

up-build: ## Build ulang image Spark dan nyalakan cluster Docker
	$(COMPOSE) up -d --build

down: ## Hentikan seluruh container Docker
	$(COMPOSE) down

ps: ## Cek status container Docker
	$(COMPOSE) ps

logs: ## Pantau log seluruh container Docker
	$(COMPOSE) logs -f --tail=100

ingest: ## Tarik data historis per jam Indonesia dari OpenAQ v3 (via uv lokal)
	$(UV) run python -m src.ingestion.fetch_indonesia

ingest-docker: ## Tarik data historis per jam Indonesia dari dalam container spark-master
	docker exec spark-master python3 -m src.ingestion.fetch_indonesia

hdfs: ## Unggah dataset mentah ke HDFS dan verifikasi direktori (setup_hdfs.sh)
	bash scripts/setup_hdfs.sh

verify-hdfs: ## Verifikasi pembacaan dataset mentah hdfs:// dari Apache Spark
	$(SPARK_SUBMIT) /opt/app/src/storage/hdfs_manager.py

preprocess: ## Jalankan cleaning, pivot long-to-wide, dan fitur temporal di Spark
	$(SPARK_SUBMIT) /opt/app/src/processing/preprocess.py

analytics: ## Jalankan 4 analisis eksploratif (Spark SQL / DataFrame API)
	$(SPARK_SUBMIT) /opt/app/src/analytics/exploratory.py

ml: ## Latih dan evaluasi Spark MLlib LinearSVC (bebas data leakage)
	$(SPARK_SUBMIT) /opt/app/src/ml/train_linear_svc.py

split-exp: ## Jalankan eksperimen perbandingan data splitting (50/50, 60/40, 70/30, 80/20)
	docker exec spark-master python3 -m src.ml.split_experiment

benchmark: ## Jalankan eksperimen skala dataset (25%, 50%, 100%)
	docker exec spark-master python3 -m src.benchmark.scale_experiment

nosql: ## Sinkronisasi ringkasan & prediksi ke MongoDB + verifikasi baca
	$(SPARK_SUBMIT) /opt/app/src/nosql/mongo_sink.py

pipeline: ## Jalankan seluruh pipeline end-to-end (Tahap 1-6: scripts/run_pipeline.sh)
	bash scripts/run_pipeline.sh

all: sync up ingest pipeline ## Setup uv, nyalakan Docker, tarik data OpenAQ, dan jalankan pipeline penuh

clean: ## Bersihkan cache Python (data mentah & outputs tetap aman)
	find src -type d -name "__pycache__" -exec rm -rf {} +
