from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.common.config_loader import hdfs_uri, load_config, local_path, save_csv, save_json, setup_logger

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

logger = setup_logger("ml.split_experiment")


def _load_or_build_ml_dataset(spark: SparkSession, cfg: dict[str, Any]) -> tuple[Any, list[str]]:
    from src.ml.features import FEATURE_COLUMNS, build_ml_dataset
    from src.storage.hdfs_manager import read_processed_from_hdfs
    ml_uri = hdfs_uri(cfg, "hdfs_ml_dataset_dir")
    try:
        ml_df = spark.read.parquet(ml_uri)
        if set(FEATURE_COLUMNS).issubset(set(ml_df.columns)) and "label" in ml_df.columns:
            logger.info("Membaca dataset ML siap pakai dari HDFS: %s", ml_uri)
            return ml_df.cache(), list(FEATURE_COLUMNS)
    except Exception:
        logger.info("Dataset ML di HDFS belum tersedia, membangun dari processed Parquet...")

    wide_df = read_processed_from_hdfs(spark, cfg)
    ml_df, feature_cols = build_ml_dataset(wide_df, cfg)
    ml_df.write.mode("overwrite").parquet(ml_uri)
    return spark.read.parquet(ml_uri).cache(), feature_cols


def run_single_split(
    spark: SparkSession,
    cfg: dict[str, Any],
    ratio: float,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    from src.ml.train_linear_svc import train_and_evaluate

    ml_df, feature_cols = _load_or_build_ml_dataset(spark, cfg)
    total_ml_rows = ml_df.count()

    train_pct = int(round(ratio * 100))
    test_pct = 100 - train_pct
    split_label = f"{train_pct}/{test_pct}"
    logger.info("--- Menjalankan Split %s (chronological | total_rows=%d) ---", split_label, total_ml_rows)

    _, preds_df, report = train_and_evaluate(
        ml_df,
        feature_cols,
        cfg,
        train_ratio_override=ratio,
    )
    preds_df.unpersist(blocking=True)
    ml_df.unpersist(blocking=True)

    m = report["linear_svc_metrics"]
    b = report["persistence_baseline_metrics"]
    cutoff_epoch = int(report["split_cutoff_epoch"])
    cutoff_utc = datetime.fromtimestamp(cutoff_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    row = {
        "split_label": split_label,
        "train_ratio": round(ratio, 2),
        "test_ratio": round(1.0 - ratio, 2),
        "split_cutoff_epoch": cutoff_epoch,
        "split_cutoff_utc": cutoff_utc,
        "train_rows": report["train_rows"],
        "test_rows": report["test_rows"],
        "train_present_classes": len(report["train_class_distribution"]["present_classes"]),
        "test_present_classes": len(report["test_class_distribution"]["present_classes"]),
        "train_sec": report["timing"]["train_sec"],
        "eval_sec": report["timing"]["eval_sec"],
        "accuracy": m["accuracy"],
        "weighted_precision": m["weighted_precision"],
        "weighted_recall": m["weighted_recall"],
        "weighted_f1": m["weighted_f1"],
        "baseline_accuracy": b["accuracy"],
        "baseline_weighted_f1": b["weighted_f1"],
    }
    detail = {
        **row,
        "train_class_distribution": report["train_class_distribution"],
        "test_class_distribution": report["test_class_distribution"],
        "per_class_metrics": m["per_class_metrics"],
        "confusion_matrix": m["confusion_matrix"],
    }

    logger.info(
        "Split %-5s | Train=%6d | Test=%6d | Cutoff=%s | Train=%.2fs | Acc=%.4f | WPrec=%.4f | WRec=%.4f | WF1=%.4f | BaseAcc=%.4f",
        split_label,
        row["train_rows"],
        row["test_rows"],
        cutoff_utc,
        row["train_sec"],
        row["accuracy"],
        row["weighted_precision"],
        row["weighted_recall"],
        row["weighted_f1"],
        row["baseline_accuracy"],
    )
    return total_ml_rows, row, detail


def _save_split_outputs(
    cfg: dict[str, Any],
    ratios: list[float],
    total_ml_rows: int,
    summary_rows: list[dict[str, Any]],
    detailed_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    best_by_f1 = max(summary_rows, key=lambda r: (r["weighted_f1"], r["accuracy"]))
    payload = {
        "experiment": "Chronological Train/Test Split Ratio Comparison",
        "algorithm": "Spark MLlib OneVsRest(LinearSVC)",
        "total_ml_rows": total_ml_rows,
        "split_ratios": ratios,
        "best_split_by_weighted_f1": best_by_f1["split_label"],
        "summary": summary_rows,
        "detailed_runs": detailed_runs,
    }
    out_dir = local_path(cfg, cfg["paths"]["local_outputs_dir"], "ml")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(payload, out_dir / "split_comparison.json")
    save_csv(summary_rows, out_dir / "split_comparison.csv")
    logger.info(
        "=== Ringkasan Perbandingan Split tersimpan di %s (Terbaik by WeightedF1: %s) ===",
        out_dir,
        best_by_f1["split_label"],
    )
    return payload


def run_split_comparison(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    ratios: list[float] = [float(r) for r in cfg["ml"].get("split_ratios", [0.50, 0.60, 0.70, 0.80])]
    summary_rows: list[dict[str, Any]] = []
    detailed_runs: list[dict[str, Any]] = []
    total_ml_rows = 0
    for ratio in ratios:
        total_ml_rows, row, detail = run_single_split(spark, cfg, ratio)
        summary_rows.append(row)
        detailed_runs.append(detail)
        spark.catalog.clearCache()
    return _save_split_outputs(cfg, ratios, total_ml_rows, summary_rows, detailed_runs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronological Train/Test Split Ratio Comparison")
    parser.add_argument("--ratio", type=float, default=None, help="Jalankan satu rasio split saja (untuk isolasi proses).")
    args = parser.parse_args()

    cfg = load_config()
    out_dir = local_path(cfg, cfg["paths"]["local_outputs_dir"], "ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ratio is not None:
        from src.common.spark_session import create_spark_session

        pct = int(round(args.ratio * 100))
        spark = create_spark_session(cfg, app_name=f"AirQualitySplit_{pct}_{100 - pct}")
        try:
            total_ml_rows, row, detail = run_single_split(spark, cfg, args.ratio)
        finally:
            spark.stop()
        tmp_path = out_dir / f"_split_tmp_{pct}.json"
        save_json({"total_ml_rows": total_ml_rows, "row": row, "detail": detail}, tmp_path)
        return

    ratios: list[float] = [float(r) for r in cfg["ml"].get("split_ratios", [0.50, 0.60, 0.70, 0.80])]
    spark_master = cfg["runtime"]["spark_master_url"]
    script_path = str(Path(__file__).resolve())
    logger.info("=== Eksperimen Perbandingan Data Splitting (%s) — Subprocess Terisolasi per Split ===", ratios)

    summary_rows: list[dict[str, Any]] = []
    detailed_runs: list[dict[str, Any]] = []
    total_ml_rows = 0
    for ratio in ratios:
        pct = int(round(ratio * 100))
        cmd = [
            "/opt/spark/bin/spark-submit",
            "--master",
            spark_master,
            "--driver-memory",
            "512m",
            script_path,
            "--ratio",
            str(ratio),
        ]
        subprocess.run(cmd, check=True)
        tmp_path = out_dir / f"_split_tmp_{pct}.json"
        with tmp_path.open("r", encoding="utf-8") as f:
            part = json.load(f)
        total_ml_rows = int(part["total_ml_rows"])
        summary_rows.append(part["row"])
        detailed_runs.append(part["detail"])
        tmp_path.unlink(missing_ok=True)

    _save_split_outputs(cfg, ratios, total_ml_rows, summary_rows, detailed_runs)


if __name__ == "__main__":
    main()
