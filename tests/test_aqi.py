from __future__ import annotations

import ast
import importlib.util
import math
import sys
import types
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable

from src.common.config_loader import get_aqi_config, get_aqi_label_map, load_config

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import types as T

    from src.ml.features import FEATURE_COLUMNS, validate_no_leakage_features
    from src.ml.train_linear_svc import train_and_evaluate
    from src.processing.aqi import add_aqi_columns

    HAS_PYSPARK = True
except ImportError:
    HAS_PYSPARK = False


PM25_TEST_CASES = [
    # (case_id, pm25, expected_aqi, expected_cat, expected_label)
    ("zero", 0.0, 0, "Good", 0.0),
    ("good_mid", 4.5, 25, "Good", 0.0),
    ("good_upper", 9.0, 50, "Good", 0.0),
    ("good_trunc", 9.09, 50, "Good", 0.0),
    ("mod_lower", 9.1, 51, "Moderate", 1.0),
    ("mod_mid", 22.25, 75, "Moderate", 1.0),
    ("mod_upper", 35.4, 100, "Moderate", 1.0),
    ("mod_trunc", 35.49, 100, "Moderate", 1.0),
    ("poor_lower", 35.5, 101, "Poor", 2.0),
    ("poor_mid", 45.45, 125, "Poor", 2.0),
    ("poor_upper", 55.4, 150, "Poor", 2.0),
    ("unhealthy_lower", 55.5, 151, "Unhealthy", 3.0),
    ("unhealthy_mid", 90.45, 175, "Unhealthy", 3.0),
    ("unhealthy_upper", 125.4, 200, "Unhealthy", 3.0),
    ("severe_lower", 125.5, 201, "Severe", 4.0),
    ("severe_mid", 175.45, 250, "Severe", 4.0),
    ("severe_upper", 225.4, 300, "Severe", 4.0),
    ("haz_lower", 225.5, 301, "Hazardous", 5.0),
    ("haz_mid", 275.45, 400, "Hazardous", 5.0),
    ("haz_upper", 325.4, 500, "Hazardous", 5.0),
    ("cap_just_above", 325.5, 500, "Hazardous", 5.0),
    ("cap_extreme", 850.0, 500, "Hazardous", 5.0),
    ("negative_small", -0.1, None, None, None),
    ("negative_large", -50.0, None, None, None),
    ("null_val", None, None, None, None),
    ("nan_val", float("nan"), None, None, None),
]


class _Expr:
    """Evaluator ekspresi minimal bergaya PySpark Column untuk pengujian tanpa JVM."""

    def __init__(self, fn: Callable[[dict[str, Any]], Any]) -> None:
        self._fn = fn

    def eval(self, row: dict[str, Any]) -> Any:
        return self._fn(row)

    def cast(self, dtype: str) -> "_Expr":
        def _cast(row: dict[str, Any]) -> Any:
            v = self.eval(row)
            if v is None:
                return None
            if dtype == "double":
                return float(v)
            if dtype == "int":
                return int(v)
            if dtype == "string":
                return str(v)
            return v

        return _Expr(_cast)

    def isNull(self) -> "_Expr":
        return _Expr(lambda row: self.eval(row) is None)

    def _binop(self, other: Any, op: Callable[[Any, Any], Any]) -> "_Expr":
        other_expr = other if isinstance(other, _Expr) else _Expr(lambda _: other)

        def _apply(row: dict[str, Any]) -> Any:
            a = self.eval(row)
            b = other_expr.eval(row)
            if a is None or b is None:
                return None
            return op(a, b)

        return _Expr(_apply)

    def __add__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a + b)

    def __sub__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a * b)

    def __truediv__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a / b)

    def __lt__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a < b)

    def __le__(self, other: Any) -> "_Expr":
        return self._binop(other, lambda a, b: a <= b)

    def __eq__(self, other: Any) -> "_Expr":  # type: ignore[override]
        return self._binop(other, lambda a, b: a == b)

    def __or__(self, other: "_Expr") -> "_Expr":
        def _or(row: dict[str, Any]) -> Any:
            a = self.eval(row)
            b = other.eval(row)
            if a is True or b is True:
                return True
            if a is False and b is False:
                return False
            return None

        return _Expr(_or)


class _WhenExpr(_Expr):
    def __init__(self, branches: list[tuple[_Expr, _Expr]], default: _Expr | None = None) -> None:
        self._branches = branches
        self._default = default
        super().__init__(self._eval_when)

    def _eval_when(self, row: dict[str, Any]) -> Any:
        for cond, val in self._branches:
            if cond.eval(row) is True:
                return val.eval(row)
        return self._default.eval(row) if self._default is not None else None

    def when(self, cond: _Expr, val: _Expr) -> "_WhenExpr":
        return _WhenExpr([*self._branches, (cond, val)], self._default)

    def otherwise(self, val: _Expr) -> "_WhenExpr":
        return _WhenExpr(self._branches, val)


class _FakeDF:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [dict(r) for r in rows]
        self.columns = list(rows[0].keys()) if rows else []

    def withColumn(self, name: str, expr: _Expr) -> "_FakeDF":
        new_rows = []
        for r in self._rows:
            nr = dict(r)
            nr[name] = expr.eval(r)
            new_rows.append(nr)
        df = _FakeDF(new_rows)
        if name not in self.columns:
            df.columns = [*self.columns, name]
        return df

    def drop(self, *cols: str) -> "_FakeDF":
        drop_set = set(cols)
        new_rows = [{k: v for k, v in r.items() if k not in drop_set} for r in self._rows]
        df = _FakeDF(new_rows)
        df.columns = [c for c in self.columns if c not in drop_set]
        return df

    def collect(self) -> list[dict[str, Any]]:
        return self._rows


def _load_aqi_module_with_fake_spark() -> types.ModuleType:
    """Muat src/processing/aqi.py dengan mock pyspark.sql.functions untuk uji lokal tanpa JVM."""
    fake_f = types.ModuleType("pyspark.sql.functions")
    fake_f.col = lambda name: _Expr(lambda row: row.get(name))  # type: ignore[attr-defined]
    fake_f.lit = lambda val: _Expr(lambda _: val)  # type: ignore[attr-defined]
    fake_f.when = lambda cond, val: _WhenExpr([(cond, val)])  # type: ignore[attr-defined]
    fake_f.isnan = lambda expr: _Expr(  # type: ignore[attr-defined]
        lambda row: isinstance(expr.eval(row), float) and math.isnan(expr.eval(row))
    )
    fake_f.floor = lambda expr: _Expr(  # type: ignore[attr-defined]
        lambda row: None
        if expr.eval(row) is None or (isinstance(expr.eval(row), float) and math.isnan(expr.eval(row)))
        else float(math.floor(expr.eval(row)))
    )

    def _spark_round(expr: _Expr, scale: int = 0) -> _Expr:
        def _do(row: dict[str, Any]) -> Any:
            v = expr.eval(row)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            q = Decimal("1") if scale == 0 else Decimal(f"1e-{scale}")
            return float(Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP))

        return _Expr(_do)

    def _spark_greatest(*exprs: _Expr) -> _Expr:
        def _do(row: dict[str, Any]) -> Any:
            vals = [
                e.eval(row)
                for e in exprs
                if e.eval(row) is not None and not (isinstance(e.eval(row), float) and math.isnan(e.eval(row)))
            ]
            return max(vals) if vals else None

        return _Expr(_do)

    fake_f.round = _spark_round  # type: ignore[attr-defined]
    fake_f.greatest = _spark_greatest  # type: ignore[attr-defined]

    fake_sql = types.ModuleType("pyspark.sql")
    fake_sql.Column = _Expr  # type: ignore[attr-defined]
    fake_sql.DataFrame = _FakeDF  # type: ignore[attr-defined]
    fake_sql.functions = fake_f  # type: ignore[attr-defined]

    fake_pyspark = types.ModuleType("pyspark")
    fake_pyspark.sql = fake_sql  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in ("pyspark", "pyspark.sql", "pyspark.sql.functions")}
    try:
        sys.modules["pyspark"] = fake_pyspark
        sys.modules["pyspark.sql"] = fake_sql
        sys.modules["pyspark.sql.functions"] = fake_f
        aqi_path = Path(__file__).resolve().parents[1] / "src" / "processing" / "aqi.py"
        spec = importlib.util.spec_from_file_location("_aqi_under_test", aqi_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class TestAqiConfigAndStaticChecks(unittest.TestCase):
    def test_config_contains_6_categories_and_breakpoints(self) -> None:
        cfg = load_config()
        aqi_cfg = get_aqi_config(cfg)
        label_map = get_aqi_label_map(cfg)

        self.assertEqual(
            label_map,
            {
                0: "Good",
                1: "Moderate",
                2: "Poor",
                3: "Unhealthy",
                4: "Severe",
                5: "Hazardous",
            },
        )
        self.assertIn("pm25", aqi_cfg["pollutants"])
        self.assertEqual(len(aqi_cfg["pollutants"]["pm25"]["breakpoints"]), 6)
        self.assertEqual(aqi_cfg["max_score"], 500)

    def test_aqi_module_uses_no_python_udf(self) -> None:
        aqi_path = Path(__file__).resolve().parents[1] / "src" / "processing" / "aqi.py"
        tree = ast.parse(aqi_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id.lower(), {"udf", "pandas_udf"})
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr.lower(), {"udf", "pandas_udf"})

    def test_feature_columns_ast_contains_no_aqi_leakage(self) -> None:
        feat_path = Path(__file__).resolve().parents[1] / "src" / "ml" / "features.py"
        tree = ast.parse(feat_path.read_text(encoding="utf-8"))
        feature_cols: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "FEATURE_COLUMNS":
                assert isinstance(node.value, ast.List)
                feature_cols = [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)]
        self.assertTrue(feature_cols)
        for col in feature_cols:
            self.assertFalse(col.startswith("aqi_"), f"Leakage col found: {col}")
            self.assertNotIn(col, {"aqi_score", "aqi_category", "label", "target_pm25", "persistence_pred"})


class TestAqiExpressionLogicWithoutJvm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.aqi_mod = _load_aqi_module_with_fake_spark()

    def test_pm25_breakpoints_boundaries_midpoints_cap_negative_null(self) -> None:
        df = _FakeDF([{"case_id": cid, "pm25": pm25, "pm10": None} for cid, pm25, _, _, _ in PM25_TEST_CASES])
        res = {r["case_id"]: r for r in self.aqi_mod.add_aqi_columns(df, self.cfg).collect()}
        for cid, _, exp_aqi, exp_cat, exp_lbl in PM25_TEST_CASES:
            with self.subTest(case_id=cid):
                self.assertEqual(res[cid]["aqi_score"], exp_aqi)
                self.assertEqual(res[cid]["aqi_category"], exp_cat)
                self.assertEqual(res[cid]["label"], exp_lbl)

    def test_multi_pollutant_greatest_and_null_handling(self) -> None:
        df = _FakeDF(
            [
                {"case_id": "pm10_dominates", "pm25": 5.0, "pm10": 160.0},
                {"case_id": "pm10_null", "pm25": 40.0, "pm10": None},
                {"case_id": "pm25_null", "pm25": None, "pm10": 54.0},
                {"case_id": "pm25_negative_pm10_valid", "pm25": -5.0, "pm10": 200.0},
                {"case_id": "both_null", "pm25": None, "pm10": None},
            ]
        )
        res = {r["case_id"]: r for r in self.aqi_mod.add_aqi_columns(df, self.cfg).collect()}

        self.assertEqual(res["pm10_dominates"]["aqi_score"], 103)
        self.assertEqual(res["pm10_dominates"]["aqi_category"], "Poor")
        self.assertEqual(res["pm10_dominates"]["label"], 2.0)

        self.assertEqual(res["pm10_null"]["aqi_score"], 112)
        self.assertEqual(res["pm10_null"]["aqi_category"], "Poor")
        self.assertEqual(res["pm10_null"]["label"], 2.0)

        self.assertEqual(res["pm25_null"]["aqi_score"], 50)
        self.assertEqual(res["pm25_null"]["aqi_category"], "Good")
        self.assertEqual(res["pm25_null"]["label"], 0.0)

        self.assertIsNone(res["pm25_negative_pm10_valid"]["aqi_pm25"])
        self.assertEqual(res["pm25_negative_pm10_valid"]["aqi_score"], 123)
        self.assertEqual(res["pm25_negative_pm10_valid"]["label"], 2.0)

        self.assertIsNone(res["both_null"]["aqi_score"])
        self.assertIsNone(res["both_null"]["aqi_category"])
        self.assertIsNone(res["both_null"]["label"])

    def test_label_to_category_expr(self) -> None:
        categories = get_aqi_config(self.cfg)["categories"]
        df = _FakeDF([{"pred": float(i)} for i in range(6)] + [{"pred": None}])
        expr = self.aqi_mod.build_label_to_category_expr("pred", categories)
        out = [r["cat"] for r in df.withColumn("cat", expr).collect()]
        self.assertEqual(out, ["Good", "Moderate", "Poor", "Unhealthy", "Severe", "Hazardous", None])


@unittest.skipUnless(HAS_PYSPARK, "PySpark tidak tersedia di environment Python lokal (jalankan di container spark-master)")
class TestAqiSparkCalculation(unittest.TestCase):
    spark: SparkSession

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("TestAqiCalculation")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_pm25_breakpoints_boundaries_midpoints_cap_negative_null(self) -> None:
        schema = T.StructType(
            [
                T.StructField("case_id", T.StringType(), False),
                T.StructField("pm25", T.DoubleType(), True),
                T.StructField("pm10", T.DoubleType(), True),
            ]
        )
        rows = [(cid, pm25, None) for cid, pm25, _, _, _ in PM25_TEST_CASES]
        df = self.spark.createDataFrame(rows, schema=schema)
        res_df = add_aqi_columns(df, self.cfg, include_sub_indices=True)
        got = {r["case_id"]: r.asDict() for r in res_df.collect()}

        for cid, _, exp_aqi, exp_cat, exp_lbl in PM25_TEST_CASES:
            with self.subTest(case_id=cid):
                actual = got[cid]
                self.assertEqual(actual["aqi_score"], exp_aqi)
                self.assertEqual(actual["aqi_category"], exp_cat)
                self.assertEqual(actual["label"], exp_lbl)

    def test_multi_pollutant_greatest_and_null_handling(self) -> None:
        schema = T.StructType(
            [
                T.StructField("case_id", T.StringType(), False),
                T.StructField("pm25", T.DoubleType(), True),
                T.StructField("pm10", T.DoubleType(), True),
            ]
        )
        rows = [
            ("pm10_dominates", 5.0, 160.0),
            ("pm10_null", 40.0, None),
            ("pm25_null", None, 54.0),
            ("pm25_negative_pm10_valid", -5.0, 200.0),
            ("both_null", None, None),
        ]
        df = self.spark.createDataFrame(rows, schema=schema)
        res = {r["case_id"]: r.asDict() for r in add_aqi_columns(df, self.cfg).collect()}

        self.assertEqual(res["pm10_dominates"]["aqi_score"], 103)
        self.assertEqual(res["pm10_dominates"]["aqi_category"], "Poor")
        self.assertEqual(res["pm10_dominates"]["label"], 2.0)
        self.assertEqual(res["pm10_null"]["aqi_score"], 112)
        self.assertEqual(res["pm25_null"]["aqi_score"], 50)
        self.assertIsNone(res["pm25_negative_pm10_valid"]["aqi_pm25"])
        self.assertEqual(res["pm25_negative_pm10_valid"]["aqi_score"], 123)
        self.assertIsNone(res["both_null"]["aqi_score"])

    def test_anti_leakage_guard(self) -> None:
        validate_no_leakage_features(FEATURE_COLUMNS)
        for bad_col in ("aqi_score", "aqi_category", "label", "aqi_pm25", "aqi_pm10", "target_pm25"):
            with self.assertRaises(ValueError):
                validate_no_leakage_features([*FEATURE_COLUMNS, bad_col])

    def test_ovr_linear_svc_handles_missing_extreme_classes(self) -> None:
        rows = []
        base_epoch = 1700000000
        cuts = [9.0, 35.4, 55.4, 125.4, 225.4]
        for i in range(80):
            cls_idx = i % 4
            pm25 = [5.0, 20.0, 45.0, 90.0][cls_idx]
            row = {
                "ts_epoch": base_epoch + i * 3600,
                "label": float(cls_idx),
                "persistence_pred": float(cls_idx),
                "pm25_t": pm25,
                "pm25_lag1": pm25 - 0.5,
                "pm25_lag2": pm25 - 1.0,
                "pm25_lag3": pm25 - 1.5,
                "pm25_lag23": pm25,
                "pm25_lag24": pm25,
                "pm25_diff_1h": 0.5,
                "pm25_roll_mean_3h": pm25 - 0.5,
                "pm25_roll_mean_6h": pm25 - 1.0,
                "pm25_roll_mean_24h": pm25,
                "pm25_roll_std_6h": 1.0,
                "pm25_24h_delta_est": 0.0,
                "pm10_24h_filled": 0.0,
                "has_pm10": 0.0,
                "target_hour_sin": math.sin(2.0 * math.pi * (i % 24) / 24.0),
                "target_hour_cos": math.cos(2.0 * math.pi * (i % 24) / 24.0),
                "target_dow_sin": 0.0,
                "target_dow_cos": 1.0,
                "target_month": 6.0,
                "target_is_weekend": 0.0,
                "latitude": -6.2,
                "longitude": 106.8,
            }
            for idx, cut in enumerate(cuts):
                row[f"pm25_24h_hinge_b{idx}"] = max(0.0, pm25 - cut)
            for idx in range(6):
                row[f"pm25_24h_regime_{idx}"] = 1.0 if idx == cls_idx else 0.0
            rows.append(row)
        ml_df = self.spark.createDataFrame(rows)
        _, preds_df, report = train_and_evaluate(ml_df, FEATURE_COLUMNS, self.cfg)
        preds_df.unpersist()

        self.assertEqual(report["algorithm"], "Spark MLlib OneVsRest(LinearSVC)")
        self.assertEqual(report["train_class_distribution"]["missing_classes"], [4, 5])
        self.assertEqual(len(report["linear_svc_metrics"]["confusion_matrix"]), 6)
        self.assertGreaterEqual(report["linear_svc_metrics"]["accuracy"], 0.7)
        self.assertIn("weighted_precision", report["linear_svc_metrics"])
        self.assertIn("weighted_recall", report["linear_svc_metrics"])
        self.assertIn("f1", report["linear_svc_metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
