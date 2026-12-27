"""Complete Phase 6 export, consistency, quantization, preprocessing, and runtime benchmark runner."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.deployment.cpu_benchmark import get_environment_identity, measure_cpu_utilization
from src.deployment.edge_inference_engine import EdgeInferenceEngine
from src.deployment.export_validator import compare_prediction_outputs
from src.deployment.latency_benchmark import measure_inference_latency
from src.deployment.memory_benchmark import measure_memory_footprint
from src.deployment.model_exporter import export_checkpoint_bundle
from src.deployment.onnx_export import extract_linear_pipeline_params
from src.deployment.preprocessing_opt import PrecomputedStandardizer
from src.deployment.quantization_validator import validate_quantized_variant
from src.deployment.throughput_benchmark import measure_throughput
from src.reliability.ood_detection import fit_mahalanobis_detector, fit_ood_detector, score_mahalanobis, score_ood


def _plot_benchmarks(fig_dir: Path, bench_df: pd.DataFrame) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Warm median & p95 latency comparison
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = np.arange(len(bench_df))
    w = 0.35
    ax.bar(x - w / 2, bench_df["warm_median_ms"], width=w, label="Median (ms)")
    ax.bar(x + w / 2, bench_df["warm_p95_ms"], width=w, label="P95 (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(bench_df["backend"], rotation=20, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Single-Window CPU Inference Latency by Backend (Dev Workstation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "backend_latency_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Artifact file size comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(bench_df["backend"], bench_df["artifact_size_bytes"] / 1024.0)
    ax.set_xlabel("Artifact Size (KB)")
    ax.set_title("Model Artifact Size Comparison (thermal_only__logistic_regression__seed42)")
    fig.tight_layout()
    fig.savefig(fig_dir / "model_size_comparison.png", dpi=160)
    plt.close(fig)

    # 3. Latency vs Validation Macro-F1
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.scatter(bench_df["warm_median_ms"], bench_df["validation_macro_f1"], s=80)
    for _, row in bench_df.iterrows():
        ax.annotate(row["backend"], (row["warm_median_ms"], row["validation_macro_f1"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Warm Median Latency (ms)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Latency vs Validation Macro-F1 (Dev Workstation CPU)")
    fig.tight_layout()
    fig.savefig(fig_dir / "latency_vs_macro_f1.png", dpi=160)
    plt.close(fig)


def run_phase6_benchmarks(
    *,
    root: str | Path = ".",
    model_id: str = "thermal_only__logistic_regression__seed42",
    report_dir: str | Path = "reports/phase6",
) -> dict[str, Any]:
    """Export, validate consistency/quantization, optimize preprocessing, and benchmark CPU backends."""
    r = Path(root)
    out = r / report_dir
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export primary model (and multimodal comparison reference)
    export_meta = export_checkpoint_bundle(model_id, root=r, export_dir="models/exported")
    mm_export_meta = export_checkpoint_bundle("multimodal__logistic_regression__seed42", root=r, export_dir="models/exported")

    # 2. Load validation split for numerical consistency & metrics (test labels NOT used)
    manifest = json.loads((r / "reports" / "paired_population_manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(r / manifest["processed_file"])
    df = df[df["quality_eligible"].astype(bool)].copy()
    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()
    features = export_meta["feature_names"]
    x_train = train[features].astype(float)
    x_val = val[features].astype(float)
    y_val = val[manifest["target_column"]].astype(int).to_numpy()

    ref_model = joblib.load(r / "models" / "checkpoints" / f"{model_id}.joblib")
    ref_preds = np.asarray(ref_model.predict(x_val), dtype=int)
    ref_probs = np.asarray(ref_model.predict_proba(x_val), dtype=float)

    # 3. Preprocessing optimization equivalence + speedup benchmark
    params = extract_linear_pipeline_params(ref_model)
    fast_std = PrecomputedStandardizer(features, params["mean"], params["scale"], dtype=np.float64)
    sklearn_scaler = ref_model.named_steps["scaler"]
    z_sklearn = sklearn_scaler.transform(x_val)
    z_numpy = fast_std.transform_frame(x_val)
    prep_max_err = float(np.max(np.abs(z_sklearn - z_numpy)))

    one_df = x_val.iloc[[0]]
    one_arr = one_df.to_numpy(dtype=np.float32)
    t_sk0 = time.perf_counter_ns()
    for _ in range(300):
        sklearn_scaler.transform(one_df)
    sk_prep_ms = ((time.perf_counter_ns() - t_sk0) / 1e6) / 300.0
    t_np0 = time.perf_counter_ns()
    for _ in range(300):
        fast_std.transform_array(one_arr)
    np_prep_ms = ((time.perf_counter_ns() - t_np0) / 1e6) / 300.0

    # 4. OOD optimization benchmark (IsolationForest vs Vectorized Mahalanobis)
    if_det = fit_ood_detector(x_train, seed=42)
    mah_det = fit_mahalanobis_detector(x_train, quantile=0.99, reg=1e-3)
    t_if0 = time.perf_counter_ns()
    for _ in range(30):
        score_ood(if_det, one_df)
    if_ood_ms = ((time.perf_counter_ns() - t_if0) / 1e6) / 30.0
    t_mh0 = time.perf_counter_ns()
    for _ in range(300):
        score_mahalanobis(mah_det, one_df)
    mah_ood_ms = ((time.perf_counter_ns() - t_mh0) / 1e6) / 300.0

    # 5. Benchmark every available backend + validate consistency & quantization
    backends_to_test = [
        "sklearn_joblib",
        "numpy_fp32",
        "numpy_int8",
        "torchscript_fp32",
        "torchscript_int8_dynamic",
    ]
    if export_meta["exports"]["onnx_fp32"].get("status") == "exported":
        backends_to_test.append("onnx_fp32")
    if export_meta["exports"]["onnx_int8"].get("status") == "quantized":
        backends_to_test.append("onnx_int8")

    consistency_rows: list[dict[str, Any]] = []
    quant_rows: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []
    ckpt_size = int((r / "models" / "checkpoints" / f"{model_id}.joblib").stat().st_size)

    for backend in backends_to_test:
        eng = EdgeInferenceEngine(model_id=model_id, backend=backend, root=r)
        eng.load_model()
        single_in = one_df if backend == "sklearn_joblib" else one_arr
        batch_in = x_val if backend == "sklearn_joblib" else x_val.to_numpy(dtype=np.float32)

        cand_probs = eng.predict_proba(batch_in)
        cand_preds = eng.predict(batch_in)
        is_quant = "int8" in backend
        cons = (
            validate_quantized_variant(
                variant_name=backend,
                fp32_preds=ref_preds,
                fp32_probs=ref_probs,
                quant_preds=cand_preds,
                quant_probs=cand_probs,
                y_true=y_val,
            )
            if is_quant
            else compare_prediction_outputs(
                variant_name=backend,
                ref_preds=ref_preds,
                ref_probs=ref_probs,
                cand_preds=cand_preds,
                cand_probs=cand_probs,
                y_true=y_val,
                prob_atol=1e-4,
            )
        )
        consistency_rows.append(cons)
        if is_quant:
            quant_rows.append(cons)

        lat = measure_inference_latency(
            lambda b=backend: EdgeInferenceEngine(model_id=model_id, backend=b, root=r).load_model() or True,
            lambda _, inp, e=eng: e.predict_proba(inp),
            single_in,
            warmup=30,
            repeats=300,
        )
        # Re-measure load accurately with engine.load_model()
        t_l0 = time.perf_counter_ns()
        tmp_e = EdgeInferenceEngine(model_id=model_id, backend=backend, root=r)
        tmp_e.load_model()
        real_load_ms = (time.perf_counter_ns() - t_l0) / 1e6
        tmp_e.close()

        mem = measure_memory_footprint(lambda e=eng, inp=single_in: [e.predict_proba(inp) for _ in range(50)])
        cpu = measure_cpu_utilization(lambda e=eng, inp=single_in: e.predict_proba(inp), iterations=200)
        thru = measure_throughput(lambda inp, e=eng: e.predict_proba(inp), batch_in, batch_size=len(x_val), repeats=30)

        size_bytes = (
            ckpt_size
            if backend == "sklearn_joblib"
            else int(export_meta["exports"][backend]["size_bytes"])
        )

        benchmark_rows.append(
            {
                "model_id": model_id,
                "backend": backend,
                "artifact_size_bytes": size_bytes,
                "parameter_count": len(features) + 1,
                "model_load_ms": real_load_ms,
                "first_inference_ms": lat["first_inference_ms"],
                "warm_median_ms": lat["warm_median_ms"],
                "warm_mean_ms": lat["warm_mean_ms"],
                "warm_p95_ms": lat["warm_p95_ms"],
                "warm_p99_ms": lat["warm_p99_ms"],
                "batch_samples_per_sec": thru["samples_per_second"],
                "cpu_utilization_pct": cpu["cpu_utilization_pct"],
                "traced_peak_kb": mem["traced_peak_kb"],
                "rss_after_mb": mem["rss_after_mb"],
                "prediction_agreement": cons["prediction_agreement"],
                "max_abs_prob_error": cons["max_abs_prob_error"],
                "validation_macro_f1": cons["macro_f1"],
                "validation_balanced_accuracy": cons["balanced_accuracy"],
                "validation_positive_recall": cons["positive_recall"],
            }
        )
        eng.close()

    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(out / "benchmark_results.csv", index=False)
    _plot_benchmarks(fig_dir, bench_df)

    consistency_payload = {
        "model_id": model_id,
        "evaluation_split": "validation",
        "samples_compared": int(len(x_val)),
        "test_labels_used": False,
        "onnx_export_status": export_meta["exports"]["onnx_fp32"]["status"],
        "onnx_missing_dependencies": export_meta["exports"]["onnx_fp32"].get("missing_dependencies", []),
        "variants": consistency_rows,
        "preprocessing_optimization": {
            "sklearn_single_row_ms": sk_prep_ms,
            "numpy_single_row_ms": np_prep_ms,
            "max_abs_scaled_feature_diff": prep_max_err,
        },
        "ood_optimization": {
            "isolation_forest_single_row_ms": if_ood_ms,
            "mahalanobis_vectorized_single_row_ms": mah_ood_ms,
        },
    }
    (r / "reports" / "phase6_export_consistency.json").write_text(
        json.dumps(consistency_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "environment": get_environment_identity(),
        "primary_model_id": model_id,
        "multimodal_reference_exported": mm_export_meta["model_version"],
        "export_metadata": export_meta,
        "consistency": consistency_payload,
        "quantization_variants": quant_rows,
        "benchmarks": benchmark_rows,
    }
    (out / "phase6_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase6_benchmarks()
    print(json.dumps({
        "onnx_status": res["consistency"]["onnx_export_status"],
        "backends_benchmarked": [b["backend"] for b in res["benchmarks"]],
        "numpy_fp32_median_ms": next(b["warm_median_ms"] for b in res["benchmarks"] if b["backend"] == "numpy_fp32"),
    }, indent=2))
