from __future__ import annotations

import math
import time
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LinearSVC, OneVsRest
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.common.config_loader import (
    get_aqi_config,
    get_aqi_label_map,
    hdfs_uri,
    load_config,
    local_path,
    save_csv,
    save_json,
    setup_logger,
)
from src.common.spark_session import create_spark_session
from src.ml.features import build_ml_dataset, validate_no_leakage_features
from src.processing.aqi import build_label_to_category_expr
from src.storage.hdfs_manager import read_processed_from_hdfs

logger = setup_logger("ml.linear_svc")


def chronological_split(
    ml_df: DataFrame,
    train_ratio: float,
) -> tuple[DataFrame, DataFrame, int]:
    cutoff_epoch = int(ml_df.approxQuantile("ts_epoch", [train_ratio], 0.001)[0])
    train_df = ml_df.filter(F.col("ts_epoch") < cutoff_epoch)
    test_df = ml_df.filter(F.col("ts_epoch") >= cutoff_epoch)
    return train_df, test_df, cutoff_epoch


def compute_class_distribution(
    df: DataFrame,
    label_map: dict[int, str],
    label_col: str = "label",
) -> dict[str, Any]:
    counts_raw = {
        int(round(float(r[label_col]))): int(r["count"])
        for r in df.groupBy(label_col).count().collect()
        if r[label_col] is not None
    }
    total = sum(counts_raw.values())
    ordered_ids = sorted(label_map.keys())
    per_class = []
    present = []
    missing = []
    for cls_id in ordered_ids:
        cnt = counts_raw.get(cls_id, 0)
        name = label_map[cls_id]
        pct = round(100.0 * cnt / total, 2) if total else 0.0
        per_class.append({"label": cls_id, "category": name, "count": cnt, "pct": pct})
        if cnt > 0:
            present.append(cls_id)
        else:
            missing.append(cls_id)
    return {
        "total_rows": total,
        "present_classes": present,
        "missing_classes": missing,
        "per_class": per_class,
    }


def compute_classification_metrics(
    pred_df: DataFrame,
    label_map: dict[int, str],
    prediction_col: str = "prediction",
) -> dict[str, Any]:
    ordered_ids = sorted(label_map.keys())
    counts = {
        (int(round(float(r["label"]))), int(round(float(r[prediction_col])))): int(r["count"])
        for r in pred_df.groupBy("label", prediction_col).count().collect()
        if r["label"] is not None and r[prediction_col] is not None
    }
    total = sum(counts.values())

    if total > 0:
        mc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol=prediction_col)
        accuracy = float(mc_eval.setMetricName("accuracy").evaluate(pred_df))
        weighted_precision = float(mc_eval.setMetricName("weightedPrecision").evaluate(pred_df))
        weighted_recall = float(mc_eval.setMetricName("weightedRecall").evaluate(pred_df))
        weighted_f1 = float(mc_eval.setMetricName("f1").evaluate(pred_df))
    else:
        accuracy = weighted_precision = weighted_recall = weighted_f1 = 0.0

    confusion_matrix: list[dict[str, Any]] = []
    per_class_metrics: list[dict[str, Any]] = []
    for actual_id in ordered_ids:
        row_dict: dict[str, Any] = {
            "actual_label": actual_id,
            "actual_category": label_map[actual_id],
        }
        tp = counts.get((actual_id, actual_id), 0)
        support = 0
        predicted_total = 0
        for pred_id in ordered_ids:
            cell = counts.get((actual_id, pred_id), 0)
            row_dict[f"pred_{pred_id}_{label_map[pred_id]}"] = cell
            support += cell
            predicted_total += counts.get((pred_id, actual_id), 0)
        confusion_matrix.append(row_dict)

        precision = tp / predicted_total if predicted_total > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class_metrics.append(
            {
                "label": actual_id,
                "category": label_map[actual_id],
                "support": support,
                "predicted_count": predicted_total,
                "present_in_test": support > 0,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )

    return {
        "total_test_rows": total,
        "accuracy": round(accuracy, 4),
        "weighted_precision": round(weighted_precision, 4),
        "weighted_recall": round(weighted_recall, 4),
        "f1": round(weighted_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion_matrix,
    }


def _extract_ovr_parameters(
    ovr_model: Any,
    feature_cols: list[str],
    label_map: dict[int, str],
    present_train_classes: list[int],
) -> tuple[dict[str, float | None], dict[str, dict[str, float | None]]]:
    intercepts: dict[str, float | None] = {}
    coefficients: dict[str, dict[str, float | None]] = {}
    submodels = list(getattr(ovr_model, "models", []))
    present_set = set(present_train_classes)

    for cls_id in sorted(label_map.keys()):
        key = f"{cls_id}_{label_map[cls_id]}"
        if cls_id not in present_set or cls_id >= len(submodels):
            intercepts[key] = None
            coefficients[key] = {}
            continue
        sub = submodels[cls_id]
        raw_intercept = float(sub.intercept)
        intercepts[key] = round(raw_intercept, 4) if math.isfinite(raw_intercept) else None
        coefficients[key] = {
            col: (round(float(coef), 4) if math.isfinite(float(coef)) else None)
            for col, coef in zip(feature_cols, sub.coefficients.toArray().tolist())
        }
    return intercepts, coefficients


def _format_confusion_matrix_lines(
    confusion_matrix: list[dict[str, Any]],
    label_map: dict[int, str],
) -> list[str]:
    ordered_ids = sorted(label_map.keys())
    corner = "Actual / Pred"
    header = f"{corner:<16}" + "".join(f"{label_map[i][:9]:>11}" for i in ordered_ids)
    lines = [header, "-" * len(header)]
    for row in confusion_matrix:
        lbl = f"{row['actual_label']}:{row['actual_category']}"
        vals = "".join(f"{row[f'pred_{i}_{label_map[i]}']:>11d}" for i in ordered_ids)
        lines.append(f"{lbl:<16}{vals}")
    return lines


def train_and_evaluate(
    ml_df: DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
    train_ratio_override: float | None = None,
) -> tuple[PipelineModel, DataFrame, dict[str, Any]]:
    validate_no_leakage_features(feature_cols)

    ml_cfg = cfg["ml"]
    svc_cfg = ml_cfg["linear_svc"]
    aqi_cfg = get_aqi_config(cfg)
    label_map = get_aqi_label_map(cfg)
    train_ratio = float(train_ratio_override if train_ratio_override is not None else ml_cfg.get("train_ratio", 0.80))

    train_df, test_df, cutoff_epoch = chronological_split(ml_df, train_ratio)
    train_df = train_df.cache()
    test_df = test_df.cache()

    train_dist = compute_class_distribution(train_df, label_map, label_col="label")
    test_dist = compute_class_distribution(test_df, label_map, label_col="label")
    present_train = train_dist["present_classes"]
    missing_train = train_dist["missing_classes"]
    missing_test = test_dist["missing_classes"]

    if len(present_train) < 2:
        train_df.unpersist()
        test_df.unpersist()
        raise ValueError(
            f"Data latih hanya memiliki {len(present_train)} kelas ({present_train}); minimal 2 kelas untuk OneVsRest."
        )
    if missing_train:
        logger.warning(
            "Kelas tidak muncul pada data latih (ditangani aman oleh OneVsRest): %s",
            [f"{c}:{label_map[c]}" for c in missing_train],
        )
    if missing_test:
        logger.warning(
            "Kelas tidak muncul pada data uji: %s",
            [f"{c}:{label_map[c]}" for c in missing_test],
        )

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="raw_features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )
    base_svc = LinearSVC(
        featuresCol="features",
        labelCol="label",
        maxIter=int(svc_cfg.get("max_iter", 100)),
        regParam=float(svc_cfg.get("reg_param", 0.1)),
        threshold=float(svc_cfg.get("threshold", 0.0)),
        standardization=bool(svc_cfg.get("standardization", False)),
    )
    ovr = OneVsRest(
        classifier=base_svc,
        featuresCol="features",
        labelCol="label",
        predictionCol="prediction",
        rawPredictionCol="rawPrediction",
    )
    pipeline = Pipeline(stages=[assembler, scaler, ovr])

    t0 = time.perf_counter()
    model = pipeline.fit(train_df)
    train_sec = time.perf_counter() - t0
    train_df.unpersist(blocking=True)

    t1 = time.perf_counter()
    predictions_df = model.transform(test_df).cache()
    metrics = compute_classification_metrics(predictions_df, label_map, prediction_col="prediction")
    eval_sec = time.perf_counter() - t1

    baseline_metrics = compute_classification_metrics(
        predictions_df,
        label_map,
        prediction_col="persistence_pred",
    )
    test_df.unpersist(blocking=True)

    ovr_stage = model.stages[-1]
    intercepts, per_class_coefficients = _extract_ovr_parameters(
        ovr_stage,
        feature_cols,
        label_map,
        present_train,
    )

    report = {
        "problem_formulation": "Next-Hour 6-Class AQI Classification (t+1 from features <= t)",
        "algorithm": "Spark MLlib OneVsRest(LinearSVC)",
        "aqi_standard": aqi_cfg.get("standard_name", "US EPA 2024 AQI"),
        "num_classes_configured": len(label_map),
        "class_mapping": {str(k): v for k, v in sorted(label_map.items())},
        "split_method": "Chronological timestamp split (no temporal leakage)",
        "split_cutoff_epoch": cutoff_epoch,
        "train_rows": train_dist["total_rows"],
        "test_rows": test_dist["total_rows"],
        "train_class_distribution": train_dist,
        "test_class_distribution": test_dist,
        "feature_columns": feature_cols,
        "hyperparameters": svc_cfg,
        "timing": {
            "train_sec": round(train_sec, 3),
            "eval_sec": round(eval_sec, 3),
        },
        "linear_svc_metrics": metrics,
        "persistence_baseline_metrics": baseline_metrics,
        "model_intercepts_per_class": intercepts,
        "feature_coefficients_per_class": per_class_coefficients,
    }

    return model, predictions_df, report


def run_ml_pipeline(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    wide_df = read_processed_from_hdfs(spark, cfg)
    ml_df, feature_cols = build_ml_dataset(wide_df, cfg)

    ml_uri = hdfs_uri(cfg, "hdfs_ml_dataset_dir")
    ml_df.write.mode("overwrite").parquet(ml_uri)
    ml_df = spark.read.parquet(ml_uri).cache()

    model, predictions_df, report = train_and_evaluate(ml_df, feature_cols, cfg)

    model_uri = hdfs_uri(cfg, "hdfs_model_dir")
    model.write().overwrite().save(model_uri)
    report["hdfs_ml_dataset_uri"] = ml_uri
    report["hdfs_model_uri"] = model_uri

    out_dir = local_path(cfg, cfg["paths"]["local_outputs_dir"], "ml")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, out_dir / "linear_svc_evaluation.json")

    cm_rows = report["linear_svc_metrics"]["confusion_matrix"]
    save_csv(cm_rows, out_dir / "confusion_matrix.csv")

    aqi_cfg = get_aqi_config(cfg)
    label_map = get_aqi_label_map(cfg)
    sample_limit = int(cfg["mongodb"].get("sample_predictions_limit", 500))
    pred_cat_expr = build_label_to_category_expr("prediction", aqi_cfg["categories"])

    sample_df = (
        predictions_df.select(
            "location_id",
            "location_name",
            "locality",
            F.date_format("datetime_utc", "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("feature_datetime_utc"),
            F.date_format("target_datetime_utc", "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("target_datetime_utc"),
            F.round("pm25_t", 2).alias("pm25_current"),
            F.round("target_pm25", 2).alias("pm25_actual_next_hour"),
            F.col("current_aqi_score").cast("int").alias("current_aqi_score"),
            F.col("current_aqi_category").alias("current_aqi_category"),
            F.col("target_aqi_score").cast("int").alias("aqi_score"),
            F.col("target_aqi_category").alias("aqi_category"),
            F.col("label").cast("double").alias("label"),
            F.col("label").cast("int").alias("actual_label"),
            F.col("prediction").cast("int").alias("predicted_label"),
            pred_cat_expr.alias("predicted_aqi_category"),
            F.lit("OneVsRest(LinearSVC)").alias("model"),
            F.lit("Spark MLlib").alias("sumber"),
        )
        .orderBy(F.desc("target_datetime_utc"))
        .limit(sample_limit)
    )
    sample_rows = [r.asDict() for r in sample_df.collect()]
    save_json(sample_rows, out_dir / "sample_predictions.json")
    save_csv(sample_rows[:100], out_dir / "sample_predictions.csv")

    m = report["linear_svc_metrics"]
    b = report["persistence_baseline_metrics"]
    logger.info("=== Hasil Evaluasi Spark MLlib OneVsRest(LinearSVC) — 6 Kelas AQI ===")
    logger.info("Train rows: %d | Test rows: %d", report["train_rows"], report["test_rows"])
    logger.info(
        "Distribusi Train: %s",
        {f"{d['label']}:{d['category']}": f"{d['count']} ({d['pct']}%)" for d in report["train_class_distribution"]["per_class"]},
    )
    logger.info(
        "Distribusi Test : %s",
        {f"{d['label']}:{d['category']}": f"{d['count']} ({d['pct']}%)" for d in report["test_class_distribution"]["per_class"]},
    )
    logger.info(
        "OvR LinearSVC -> Accuracy=%.4f | WeightedPrecision=%.4f | WeightedRecall=%.4f | WeightedF1=%.4f",
        m["accuracy"],
        m["weighted_precision"],
        m["weighted_recall"],
        m["f1"],
    )
    logger.info(
        "Baseline      -> Accuracy=%.4f | WeightedPrecision=%.4f | WeightedRecall=%.4f | WeightedF1=%.4f (Persistence t->t+1)",
        b["accuracy"],
        b["weighted_precision"],
        b["weighted_recall"],
        b["f1"],
    )
    logger.info("=== Confusion Matrix (6 Kelas AQI) ===")
    for line in _format_confusion_matrix_lines(cm_rows, label_map):
        logger.info("  %s", line)
    logger.info("Model tersimpan di HDFS: %s", model_uri)

    predictions_df.unpersist()
    ml_df.unpersist()
    return report


def main() -> None:
    cfg = load_config()
    spark = create_spark_session(cfg, app_name="AirQualityMulticlassLinearSVC")
    try:
        run_ml_pipeline(spark, cfg)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
