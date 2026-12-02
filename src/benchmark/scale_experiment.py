from __future__ import annotations

import time
from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.common.config_loader import hdfs_uri, load_config, local_path, save_csv, save_json, setup_logger
from src.common.spark_session import create_spark_session
from src.ml.features import build_ml_dataset
from src.ml.train_linear_svc import train_and_evaluate
from src.processing.preprocess import preprocess_dataframe
from src.storage.hdfs_manager import read_raw_from_hdfs

logger = setup_logger("benchmark.scale")


def compute_scale_quantiles(spark: SparkSession, cfg: dict[str, Any]) -> list[tuple[float, float]]:
    fractions: list[float] = [float(f) for f in cfg["benchmark"]["fractions"]]
    full_epochs = read_raw_from_hdfs(spark, cfg).select(F.unix_timestamp("datetime_utc").alias("ts")).dropna()
    quantiles = full_epochs.approxQuantile("ts", fractions, 0.001)
    return list(zip(fractions, quantiles))


def run_single_scale(
    spark: SparkSession,
    cfg: dict[str, Any],
    frac: float,
    max_epoch: float,
) -> dict[str, Any]:
    logger.info("=== Eksperimen Skala Data: %.0f%% ===", frac * 100)
    t_total_start = time.perf_counter()

    # 1. Ukur waktu baca dari HDFS (dengan filter skala kronologis)
    t0 = time.perf_counter()
    raw_df = read_raw_from_hdfs(spark, cfg)
    if frac < 1.0:
        raw_df = raw_df.filter(F.unix_timestamp("datetime_utc") <= int(max_epoch))
    raw_df = raw_df.cache()
    raw_rows = raw_df.count()
    hdfs_read_sec = time.perf_counter() - t0

    # 2. Ukur waktu preprocessing (cleaning + pivot + fitur temporal + AQI)
    t1 = time.perf_counter()
    wide_df, pre_audit = preprocess_dataframe(raw_df, cfg)
    wide_tmp_uri = f"{hdfs_uri(cfg, 'hdfs_processed_dir')}_bench_tmp"
    wide_df.write.mode("overwrite").parquet(wide_tmp_uri)
    wide_rows = pre_audit["wide_rows_after_pivot"]
    preprocessing_sec = time.perf_counter() - t1
    raw_df.unpersist(blocking=True)

    # 3. Ukur waktu feature engineering window (lag/rolling/target t+1)
    t2 = time.perf_counter()
    wide_clean_df = spark.read.parquet(wide_tmp_uri)
    ml_df, feature_cols = build_ml_dataset(wide_clean_df, cfg)
    bench_tmp_uri = f"{hdfs_uri(cfg, 'hdfs_ml_dataset_dir')}_bench_tmp"
    ml_df.write.mode("overwrite").parquet(bench_tmp_uri)
    ml_clean_df = spark.read.parquet(bench_tmp_uri).cache()
    ml_rows = ml_clean_df.count()
    feature_eng_sec = time.perf_counter() - t2

    # 4. Ukur waktu pelatihan & evaluasi LinearSVC (lineage bersih dari Parquet)
    _, preds_df, report = train_and_evaluate(ml_clean_df, feature_cols, cfg)
    preds_df.unpersist(blocking=True)
    ml_clean_df.unpersist(blocking=True)

    ml_train_sec = report["timing"]["train_sec"]
    ml_eval_sec = report["timing"]["eval_sec"]
    total_sec = time.perf_counter() - t_total_start
    m = report["linear_svc_metrics"]

    row = {
        "scale_fraction": frac,
        "scale_label": f"{int(frac * 100)}%",
        "raw_rows": raw_rows,
        "clean_long_rows": pre_audit["clean_long_rows"],
        "wide_rows": wide_rows,
        "ml_rows": ml_rows,
        "train_rows": report["train_rows"],
        "test_rows": report["test_rows"],
        "train_present_classes": len(report["train_class_distribution"]["present_classes"]),
        "test_present_classes": len(report["test_class_distribution"]["present_classes"]),
        "hdfs_read_sec": round(hdfs_read_sec, 3),
        "preprocessing_sec": round(preprocessing_sec, 3),
        "feature_eng_sec": round(feature_eng_sec, 3),
        "ml_train_sec": round(ml_train_sec, 3),
        "ml_eval_sec": round(ml_eval_sec, 3),
        "total_sec": round(total_sec, 3),
        "accuracy": m["accuracy"],
        "weighted_precision": m["weighted_precision"],
        "weighted_recall": m["weighted_recall"],
        "weighted_f1": m["weighted_f1"],
    }

    logger.info(
        "Skala %s | raw=%d | ml=%d | HDFS=%.2fs | Preproc=%.2fs | Train=%.2fs | Total=%.2fs | Acc=%.4f | WeightedF1=%.4f",
        row["scale_label"],
        row["raw_rows"],
        row["ml_rows"],
        row["hdfs_read_sec"],
        row["preprocessing_sec"],
        row["ml_train_sec"],
        row["total_sec"],
        row["accuracy"],
        row["weighted_f1"],
    )
    spark.catalog.clearCache()
    return row


def run_scale_benchmark(spark: SparkSession, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    scale_pairs = compute_scale_quantiles(spark, cfg)
    results = [run_single_scale(spark, cfg, frac, max_epoch) for frac, max_epoch in scale_pairs]
    out_dir = local_path(cfg, cfg["paths"]["local_outputs_dir"], "benchmark")
    save_json(results, out_dir / "scale_results.json")
    save_csv(results, out_dir / "scale_results.csv")
    logger.info("Hasil benchmark skala tersimpan di %s", out_dir)
    return results


def main() -> None:
    cfg = load_config()
    # Hitung batas kronologis terlebih dahulu, lalu isolasi tiap skala dalam SparkSession bersih
    # agar memori executor, broadcast block, dan riwayat Spark UI tidak menumpuk (bebas OOM 137).
    spark_q = create_spark_session(cfg, app_name="AirQualityScaleQuantiles")
    try:
        scale_pairs = compute_scale_quantiles(spark_q, cfg)
    finally:
        spark_q.stop()

    results: list[dict[str, Any]] = []
    for frac, max_epoch in scale_pairs:
        spark = create_spark_session(cfg, app_name=f"AirQualityScaleBenchmark_{int(frac * 100)}pct")
        try:
            results.append(run_single_scale(spark, cfg, frac, max_epoch))
        finally:
            spark.stop()

    out_dir = local_path(cfg, cfg["paths"]["local_outputs_dir"], "benchmark")
    save_json(results, out_dir / "scale_results.json")
    save_csv(results, out_dir / "scale_results.csv")
    logger.info("Hasil benchmark skala tersimpan di %s", out_dir)


if __name__ == "__main__":
    main()
