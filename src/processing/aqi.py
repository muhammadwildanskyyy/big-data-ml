from __future__ import annotations

from typing import Any

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from src.common.config_loader import get_aqi_config

FORBIDDEN_AQI_ML_FEATURES: frozenset[str] = frozenset(
    {
        "aqi_score",
        "aqi_category",
        "label",
        "target_pm25",
        "target_aqi_score",
        "target_aqi_category",
        "current_aqi_score",
        "current_aqi_category",
        "persistence_pred",
    }
)


def is_forbidden_ml_feature(col_name: str) -> bool:
    return col_name in FORBIDDEN_AQI_ML_FEATURES or col_name.startswith("aqi_")


def build_sub_index_expr(
    col_name: str,
    breakpoints: list[list[float]],
    truncate_decimals: int = 1,
    max_score: int = 500,
) -> Column:
    """Bangun ekspresi native PySpark SQL untuk sub-indeks AQI satu polutan.

    Menggunakan interpolasi linear bertingkat tanpa Python UDF:
    I = ((I_high - I_low) / (C_high - C_low)) * (C - C_low) + I_low
    Nilai null, NaN, atau negatif dikembalikan sebagai NULL.
    Nilai di atas C_high tertinggi di-cap ke max_score (500).
    """
    raw = F.col(col_name).cast("double")
    if truncate_decimals > 0:
        scale = float(10 ** truncate_decimals)
        truncated = F.floor((raw + F.lit(1e-12)) * F.lit(scale)) / F.lit(scale)
    else:
        truncated = F.floor(raw + F.lit(1e-12))

    expr = F.when(raw.isNull() | F.isnan(raw) | (raw < F.lit(0.0)), F.lit(None).cast("int"))
    for c_low, c_high, i_low, i_high in breakpoints:
        c_low_f = float(c_low)
        c_high_f = float(c_high)
        i_low_f = float(i_low)
        i_high_f = float(i_high)
        slope = (i_high_f - i_low_f) / (c_high_f - c_low_f)
        clamped = F.greatest(F.lit(c_low_f), truncated)
        aqi_val = F.round(F.lit(slope) * (clamped - F.lit(c_low_f)) + F.lit(i_low_f), 0).cast("int")
        expr = expr.when(truncated <= F.lit(c_high_f), aqi_val)

    return expr.otherwise(F.lit(int(max_score)).cast("int"))


def build_aqi_category_expr(aqi_col_name: str, categories: list[dict[str, Any]]) -> Column:
    """Petakan aqi_score (int) ke aqi_category (string) memakai ekspresi native PySpark."""
    aqi_col = F.col(aqi_col_name).cast("int")
    ordered = sorted(categories, key=lambda c: int(c["aqi_low"]))
    expr = F.when(aqi_col.isNull() | (aqi_col < F.lit(0)), F.lit(None).cast("string"))
    for idx, cat in enumerate(ordered):
        name = str(cat["name"])
        if idx == len(ordered) - 1:
            expr = expr.otherwise(F.lit(name))
        else:
            expr = expr.when(aqi_col <= F.lit(int(cat["aqi_high"])), F.lit(name))
    return expr


def build_aqi_label_expr(aqi_col_name: str, categories: list[dict[str, Any]]) -> Column:
    """Petakan aqi_score (int) ke label multiclass (double 0.0-5.0) memakai ekspresi native PySpark."""
    aqi_col = F.col(aqi_col_name).cast("int")
    ordered = sorted(categories, key=lambda c: int(c["aqi_low"]))
    expr = F.when(aqi_col.isNull() | (aqi_col < F.lit(0)), F.lit(None).cast("double"))
    for idx, cat in enumerate(ordered):
        lbl = float(cat["label"])
        if idx == len(ordered) - 1:
            expr = expr.otherwise(F.lit(lbl).cast("double"))
        else:
            expr = expr.when(aqi_col <= F.lit(int(cat["aqi_high"])), F.lit(lbl).cast("double"))
    return expr


def build_label_to_category_expr(label_col_name: str, categories: list[dict[str, Any]]) -> Column:
    """Petakan label numerik (0.0-5.0) kembali ke nama aqi_category secara native di Spark."""
    lbl_col = F.col(label_col_name).cast("int")
    ordered = sorted(categories, key=lambda c: int(round(float(c["label"]))))
    expr = F.when(lbl_col.isNull(), F.lit(None).cast("string"))
    for cat in ordered:
        expr = expr.when(lbl_col == F.lit(int(round(float(cat["label"])))), F.lit(str(cat["name"])))
    return expr.otherwise(F.lit("Unknown"))


def add_aqi_columns(
    df: DataFrame,
    cfg: dict[str, Any],
    include_sub_indices: bool = True,
    col_overrides: dict[str, str] | None = None,
) -> DataFrame:
    """Hitung sub-indeks AQI per polutan yang tersedia, aqi_score, aqi_category, dan label.

    Jika lebih dari satu polutan tersedia pada baris yang sama, aqi_score diambil dari
    nilai maksimum (F.greatest) antar sub-indeks yang non-null.
    `col_overrides` memungkinkan sumber kolom rata-rata (mis. pm25_24h_avg) per standar US EPA 24-jam.
    """
    aqi_cfg = get_aqi_config(cfg)
    max_score = int(aqi_cfg.get("max_score", 500))
    categories = aqi_cfg["categories"]
    pollutant_specs: dict[str, Any] = aqi_cfg["pollutants"]
    overrides = col_overrides or {}

    resolved: list[tuple[str, str]] = []
    for p in pollutant_specs:
        src_col = overrides.get(p, p)
        if src_col in df.columns:
            resolved.append((p, src_col))
        elif p in df.columns:
            resolved.append((p, p))

    if not resolved:
        raise ValueError(
            f"Tidak ada kolom polutan AQI terkonfigurasi ({list(pollutant_specs)}) pada DataFrame: {df.columns}"
        )

    out_df = df
    sub_cols: list[str] = []
    for pollutant, src_col in resolved:
        spec = pollutant_specs[pollutant]
        sub_col = f"aqi_{pollutant}"
        out_df = out_df.withColumn(
            sub_col,
            build_sub_index_expr(
                col_name=src_col,
                breakpoints=spec["breakpoints"],
                truncate_decimals=int(spec.get("truncate_decimals", 1)),
                max_score=max_score,
            ),
        )
        sub_cols.append(sub_col)

    if len(sub_cols) == 1:
        aqi_score_expr = F.col(sub_cols[0]).cast("int")
    else:
        aqi_score_expr = F.greatest(*[F.col(c) for c in sub_cols]).cast("int")

    out_df = (
        out_df.withColumn("aqi_score", aqi_score_expr)
        .withColumn("aqi_category", build_aqi_category_expr("aqi_score", categories))
        .withColumn("label", build_aqi_label_expr("aqi_score", categories))
    )

    if not include_sub_indices:
        out_df = out_df.drop(*sub_cols)
    return out_df
