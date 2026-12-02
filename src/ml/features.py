from __future__ import annotations

import math
from typing import Any

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.common.config_loader import get_aqi_config
from src.processing.aqi import add_aqi_columns, is_forbidden_ml_feature

# Fitur murni dari waktu <= t (lag/rolling/diff/piecewise-linear konsentrasi) + fitur kalender target t+1 + spasial.
# Kolom aqi_score, aqi_category, label, dan seluruh sub-indeks aqi_* dilarang masuk ke sini.
FEATURE_COLUMNS: list[str] = [
    "pm25_t",
    "pm25_lag1",
    "pm25_lag2",
    "pm25_lag3",
    "pm25_lag23",
    "pm25_lag24",
    "pm25_diff_1h",
    "pm25_roll_mean_3h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_6h",
    "pm25_24h_delta_est",
    "pm25_24h_hinge_b0",
    "pm25_24h_hinge_b1",
    "pm25_24h_hinge_b2",
    "pm25_24h_hinge_b3",
    "pm25_24h_hinge_b4",
    "pm25_24h_regime_0",
    "pm25_24h_regime_1",
    "pm25_24h_regime_2",
    "pm25_24h_regime_3",
    "pm25_24h_regime_4",
    "pm25_24h_regime_5",
    "pm10_24h_filled",
    "has_pm10",
    "target_hour_sin",
    "target_hour_cos",
    "target_dow_sin",
    "target_dow_cos",
    "target_month",
    "target_is_weekend",
    "latitude",
    "longitude",
]


def validate_no_leakage_features(feature_cols: list[str]) -> None:
    """Pastikan tidak ada kolom AQI/target yang bocor ke dalam VectorAssembler."""
    leaked = [col for col in feature_cols if is_forbidden_ml_feature(col)]
    if leaked:
        raise ValueError(
            f"Terdeteksi fitur terlarang (potensi target/AQI leakage) pada VectorAssembler: {leaked}"
        )


def build_ml_dataset(wide_df: DataFrame, cfg: dict[str, Any]) -> tuple[DataFrame, list[str]]:
    """Bangun dataset klasifikasi multiclass AQI jam berikutnya (t+1) dari fitur <= t.

    Label 6 kelas (0.0-5.0) diambil dari status AQI pada waktu t + horizon_hours (default +1 jam)
    dengan penyelarasan timestamp tepat detik, sehingga bebas temporal & target leakage.
    """
    validate_no_leakage_features(FEATURE_COLUMNS)

    ml_cfg = cfg["ml"]
    aqi_cfg = get_aqi_config(cfg)
    target_col = ml_cfg["target_pollutant"]
    horizon_sec = int(ml_cfg.get("horizon_hours", 1)) * 3600
    utc_offset = int(cfg["preprocessing"].get("utc_offset_hours", 7))
    avg_hours = int(aqi_cfg.get("averaging_window_hours", 24))

    enriched_df = wide_df
    if "pm25_24h_avg" not in enriched_df.columns or not {"aqi_score", "aqi_category", "label"}.issubset(
        set(enriched_df.columns)
    ):
        w_aqi = (
            Window.partitionBy("location_id")
            .orderBy(F.unix_timestamp("datetime_utc"))
            .rangeBetween(-(avg_hours - 1) * 3600, 0)
        )
        col_overrides: dict[str, str] = {}
        for pollutant in aqi_cfg["pollutants"]:
            if pollutant in enriched_df.columns:
                avg_col = f"{pollutant}_24h_avg"
                if avg_col not in enriched_df.columns:
                    enriched_df = enriched_df.withColumn(avg_col, F.avg(F.col(pollutant)).over(w_aqi))
                col_overrides[pollutant] = avg_col
        enriched_df = add_aqi_columns(enriched_df, cfg, include_sub_indices=True, col_overrides=col_overrides)

    if "pm10_24h_avg" not in enriched_df.columns:
        enriched_df = enriched_df.withColumn("pm10_24h_avg", F.lit(None).cast("double"))

    base_df = (
        enriched_df.filter(F.col(target_col).isNotNull() & F.col("label").isNotNull())
        .withColumn("ts_epoch", F.unix_timestamp("datetime_utc"))
        .withColumn("pm25_t", F.col(target_col).cast("double"))
        .withColumn("pm25_roll_mean_24h", F.col("pm25_24h_avg").cast("double"))
        .withColumn("pm10_24h_filled", F.coalesce(F.col("pm10_24h_avg").cast("double"), F.lit(0.0)))
        .withColumn("has_pm10", F.when(F.col("pm10_24h_avg").isNotNull(), F.lit(1.0)).otherwise(F.lit(0.0)))
        .withColumn("current_aqi_score", F.col("aqi_score").cast("int"))
        .withColumn("current_aqi_category", F.col("aqi_category").cast("string"))
        .withColumn("_current_label", F.col("label").cast("double"))
    )

    w_ord = Window.partitionBy("location_id").orderBy("ts_epoch")
    w_lag1 = w_ord.rangeBetween(-3600, -3600)
    w_lag2 = w_ord.rangeBetween(-7200, -7200)
    w_lag3 = w_ord.rangeBetween(-10800, -10800)
    w_lag23 = w_ord.rangeBetween(-23 * 3600, -23 * 3600)
    w_lag24 = w_ord.rangeBetween(-25 * 3600, -23 * 3600)
    w_roll3 = w_ord.rangeBetween(-3 * 3600, 0)
    w_roll6 = w_ord.rangeBetween(-6 * 3600, 0)

    two_pi = 2.0 * math.pi

    feat_df = (
        base_df.withColumn("target_pm25", F.lead("pm25_t", 1).over(w_ord))
        .withColumn("target_aqi_score", F.lead("current_aqi_score", 1).over(w_ord))
        .withColumn("target_aqi_category", F.lead("current_aqi_category", 1).over(w_ord))
        .withColumn("target_label", F.lead("_current_label", 1).over(w_ord))
        .withColumn("target_ts_epoch", F.lead("ts_epoch", 1).over(w_ord))
        .withColumn("target_datetime_utc", F.lead("datetime_utc", 1).over(w_ord))
        # Fitur lag strictly pada waktu <= t (berbasis detik aktual agar bebas gap)
        .withColumn("pm25_lag1", F.first("pm25_t").over(w_lag1))
        .withColumn("pm25_lag2", F.first("pm25_t").over(w_lag2))
        .withColumn("pm25_lag3", F.first("pm25_t").over(w_lag3))
        .withColumn("pm25_lag24", F.avg("pm25_t").over(w_lag24))
        .withColumn("pm25_lag23", F.coalesce(F.first("pm25_t").over(w_lag23), F.col("pm25_lag24")))
        .withColumn("pm25_roll_mean_3h", F.avg("pm25_t").over(w_roll3))
        .withColumn("pm25_roll_mean_6h", F.avg("pm25_t").over(w_roll6))
        .withColumn("pm25_roll_std_6h", F.coalesce(F.stddev_samp("pm25_t").over(w_roll6), F.lit(0.0)))
        .withColumn("pm25_diff_1h", F.col("pm25_t") - F.col("pm25_lag1"))
        .withColumn("pm25_24h_delta_est", (F.col("pm25_t") - F.col("pm25_lag23")) / F.lit(float(avg_hours)))
        # Validasi horizon prediksi tepat 1 jam ke depan
        .filter((F.col("target_ts_epoch") - F.col("ts_epoch")) == horizon_sec)
        .filter(F.col("target_pm25").isNotNull() & F.col("target_label").isNotNull())
    )

    # Basis piecewise-linear (hinge spline & indikator rezim konsentrasi pada waktu <= t)
    # Diambil langsung dari breakpoint konfigurasi agar OneVsRest(LinearSVC) dapat memisahkan kelas interval tengah.
    pm25_bps = aqi_cfg["pollutants"]["pm25"]["breakpoints"]
    upper_cuts = [float(bp[1]) for bp in pm25_bps[:-1]]  # [9.0, 35.4, 55.4, 125.4, 225.4]
    pm25_24h_trunc = F.floor((F.col("pm25_roll_mean_24h") + F.lit(1e-12)) * F.lit(10.0)) / F.lit(10.0)

    for idx, cut in enumerate(upper_cuts):
        feat_df = feat_df.withColumn(
            f"pm25_24h_hinge_b{idx}",
            F.greatest(F.lit(0.0), F.col("pm25_roll_mean_24h") - F.lit(cut)),
        )

    for idx in range(len(pm25_bps)):
        if idx == 0:
            cond = pm25_24h_trunc <= F.lit(upper_cuts[0])
        elif idx == len(pm25_bps) - 1:
            cond = pm25_24h_trunc > F.lit(upper_cuts[-1])
        else:
            cond = (pm25_24h_trunc > F.lit(upper_cuts[idx - 1])) & (pm25_24h_trunc <= F.lit(upper_cuts[idx]))
        feat_df = feat_df.withColumn(
            f"pm25_24h_regime_{idx}",
            F.when(cond, F.lit(1.0)).otherwise(F.lit(0.0)),
        )

    # Fitur temporal untuk jam target t+1 (diketahui di muka sebelum t+1 terjadi)
    target_local = F.expr(f"target_datetime_utc + INTERVAL {utc_offset} HOURS")
    feat_df = (
        feat_df.withColumn("_target_local_ts", target_local)
        .withColumn("_target_hour", F.hour("_target_local_ts").cast("double"))
        .withColumn("_target_dow", F.dayofweek("_target_local_ts").cast("double"))
        .withColumn("target_month", F.month("_target_local_ts").cast("double"))
        .withColumn("target_is_weekend", F.when(F.col("_target_dow").isin([1.0, 7.0]), 1.0).otherwise(0.0))
        .withColumn("target_hour_sin", F.sin(F.lit(two_pi) * F.col("_target_hour") / F.lit(24.0)))
        .withColumn("target_hour_cos", F.cos(F.lit(two_pi) * F.col("_target_hour") / F.lit(24.0)))
        .withColumn("target_dow_sin", F.sin(F.lit(two_pi) * F.col("_target_dow") / F.lit(7.0)))
        .withColumn("target_dow_cos", F.cos(F.lit(two_pi) * F.col("_target_dow") / F.lit(7.0)))
        .withColumn("label", F.col("target_label").cast("double"))
        .withColumn("persistence_pred", F.col("_current_label").cast("double"))
    )

    select_cols = [
        "location_id",
        "location_name",
        "locality",
        "datetime_utc",
        "target_datetime_utc",
        "ts_epoch",
        "target_pm25",
        "current_aqi_score",
        "current_aqi_category",
        "target_aqi_score",
        "target_aqi_category",
        "label",
        "persistence_pred",
        *FEATURE_COLUMNS,
    ]
    clean_ml_df = feat_df.select(*select_cols).dropna(subset=[*FEATURE_COLUMNS, "label"])
    return clean_ml_df, list(FEATURE_COLUMNS)
