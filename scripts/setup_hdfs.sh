#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/bin:/opt/homebrew/bin:/Applications/Docker.app/Contents/Resources/bin:${PATH}"

RAW_LOCAL="data/raw/openaq_indonesia_hourly.jsonl"
META_LOCAL="data/raw/ingestion_metadata.json"
HDFS_BASE="/air_quality"
HDFS_RAW="${HDFS_BASE}/raw"
HDFS_PROC="${HDFS_BASE}/processed"
HDFS_MODELS="${HDFS_BASE}/models"
AUDIT_OUT="outputs/hdfs/hdfs_verification.txt"
WEBHDFS="http://namenode:9870/webhdfs/v1"

if [ ! -f "${RAW_LOCAL}" ]; then
  echo "ERROR: File mentah tidak ditemukan di ${RAW_LOCAL}. Jalankan ingestion terlebih dahulu." >&2
  exit 1
fi

mkdir -p "$(dirname "${AUDIT_OUT}")"

{
  echo "=== [1/4] Menunggu HDFS NameNode siap (port 8020 & keluar dari SafeMode) ==="
  for i in $(seq 1 60); do
    if docker exec namenode bash -c "exec 3<>/dev/tcp/namenode/8020" >/dev/null 2>&1; then
      jmx_out="$(docker exec namenode curl -sf "http://namenode:9870/jmx?qry=Hadoop:service=NameNode,name=FSNamesystemState" 2>/dev/null || true)"
      if echo "${jmx_out}" | grep -q '"FSState"[[:space:]]*:[[:space:]]*"Operational"'; then
        break
      fi
    fi
    if [ "$i" -eq 60 ]; then
      echo "ERROR: NameNode masih dalam SafeMode / belum Operational setelah menunggu." >&2
      exit 1
    fi
    sleep 3
  done
  echo "NameNode Operational (SafeMode OFF) & port 8020 siap."

  echo "=== [2/4] Membuat struktur direktori HDFS ==="
  for dir in "${HDFS_RAW}" "${HDFS_PROC}" "${HDFS_MODELS}"; do
    docker exec namenode curl -sf -X PUT "${WEBHDFS}${dir}?op=MKDIRS&user.name=root" >/dev/null
  done
  echo "Direktori HDFS siap: ${HDFS_RAW}, ${HDFS_PROC}, ${HDFS_MODELS}"

  echo "=== [3/4] Mengunggah dataset mentah OpenAQ ke HDFS ==="
  docker exec namenode curl -sfL -X PUT -T /opt/data/raw/openaq_indonesia_hourly.jsonl \
    "${WEBHDFS}${HDFS_RAW}/openaq_indonesia_hourly.jsonl?op=CREATE&overwrite=true&user.name=root" >/dev/null
  if [ -f "${META_LOCAL}" ]; then
    docker exec namenode curl -sfL -X PUT -T /opt/data/raw/ingestion_metadata.json \
      "${WEBHDFS}${HDFS_RAW}/ingestion_metadata.json?op=CREATE&overwrite=true&user.name=root" >/dev/null
  fi
  echo "Upload selesai."

  echo "=== [4/4] Verifikasi struktur & ukuran direktori HDFS ==="
  echo "--- WebHDFS LISTSTATUS ${HDFS_BASE} ---"
  docker exec namenode curl -sf "${WEBHDFS}${HDFS_BASE}?op=LISTSTATUS&user.name=root"
  echo ""
  echo "--- WebHDFS LISTSTATUS ${HDFS_RAW} ---"
  docker exec namenode curl -sf "${WEBHDFS}${HDFS_RAW}?op=LISTSTATUS&user.name=root"
  echo ""
  echo "--- WebHDFS GETCONTENTSUMMARY ${HDFS_RAW} ---"
  docker exec namenode curl -sf "${WEBHDFS}${HDFS_RAW}?op=GETCONTENTSUMMARY&user.name=root"
  echo ""
} | tee "${AUDIT_OUT}"

echo "Bukti verifikasi HDFS tersimpan di ${AUDIT_OUT}"
