"""Execute Phase 5 replay scenarios and generate runtime benchmark artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.runtime.replay_controller import ReplayController


def run_phase5_scenarios_and_benchmarks(
    *,
    root: str | Path = ".",
    db_path: str | Path = "data/monitoring.db",
    report_dir: str | Path = "reports/phase5",
) -> dict[str, Any]:
    r = Path(root)
    out = r / report_dir
    out.mkdir(parents=True, exist_ok=True)
    scenario_dir = r / "configs" / "replay_scenarios"
    scenario_files = sorted(scenario_dir.glob("*.yaml"))
    if not scenario_files:
        raise FileNotFoundError(f"No replay scenarios found in {scenario_dir}")

    ctrl = ReplayController(db_path=r / db_path, root=r)
    benchmark_rows: list[dict[str, Any]] = []
    scenario_summaries: list[dict[str, Any]] = []

    try:
        for sc_file in scenario_files:
            cfg = yaml.safe_load(sc_file.read_text(encoding="utf-8"))
            ctrl.start(
                r / cfg["source_recording"],
                model_id=cfg["model_id"],
                start_time=cfg.get("start_time"),
                end_time=cfg.get("end_time"),
                playback_speed=float(cfg.get("playback_speed", 1.0)),
                fast_mode=bool(cfg.get("fast_mode", True)),
            )
            status = ctrl.run_all()
            perf = ctrl.perf.summary(
                windows_generated=status["windows_generated"],
                predictions_generated=status["predictions_generated"],
                active_alerts=status["active_alerts"],
            )
            alerts_in_sess = ctrl.db.get_alerts(session_id=status["session_id"], limit=500)
            categories: dict[str, int] = {}
            rules: dict[str, int] = {}
            for a in alerts_in_sess:
                categories[a["alert_category"]] = categories.get(a["alert_category"], 0) + 1
                rules[a["triggering_rule"]] = rules.get(a["triggering_rule"], 0) + 1

            stages = perf["stages"]
            benchmark_rows.append(
                {
                    "scenario_id": cfg["scenario_id"],
                    "session_id": status["session_id"],
                    "model_version": status["model_version"],
                    "records_processed": status["records_processed"],
                    "windows_generated": status["windows_generated"],
                    "predictions_generated": status["predictions_generated"],
                    "windows_rejected": status["windows_rejected"],
                    "alerts_generated": status["alerts_generated"],
                    "replay_records_per_second": perf["replay_records_per_second"],
                    "data_read_median_ms": stages["data_read"]["median_ms"],
                    "buffer_window_median_ms": stages["buffer_and_window"]["median_ms"],
                    "preprocessing_median_ms": stages["preprocessing"]["median_ms"],
                    "inference_median_ms": stages["inference"]["median_ms"],
                    "postprocessing_median_ms": stages["reliability_postprocessing"]["median_ms"],
                    "alert_median_ms": stages["alert_processing"]["median_ms"],
                    "db_write_median_ms": stages["database_write"]["median_ms"],
                    "end_to_end_median_ms": stages["end_to_end"]["median_ms"],
                    "end_to_end_p95_ms": stages["end_to_end"]["p95_ms"],
                    "rss_memory_mb": perf["rss_memory_mb"],
                    "tracemalloc_peak_mb": perf["tracemalloc_peak_mb"],
                }
            )
            scenario_summaries.append(
                {
                    "scenario_id": cfg["scenario_id"],
                    "status": status,
                    "alert_categories": categories,
                    "triggering_rules": rules,
                    "performance": perf,
                }
            )
    finally:
        ctrl.close()

    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(out / "runtime_benchmarks.csv", index=False)

    summary_payload = {
        "scenarios_executed": len(scenario_summaries),
        "total_records_processed": int(bench_df["records_processed"].sum()),
        "total_windows_generated": int(bench_df["windows_generated"].sum()),
        "total_predictions_generated": int(bench_df["predictions_generated"].sum()),
        "total_windows_rejected": int(bench_df["windows_rejected"].sum()),
        "total_alerts_generated": int(bench_df["alerts_generated"].sum()),
        "scenarios": scenario_summaries,
        "disclaimer": "Accelerated recorded-data replay throughput on development machine; not physical sensor acquisition.",
    }
    (out / "phase5_demo_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Phase 5 Runtime Performance Benchmarks",
        "",
        "Measurements reflect accelerated sequential recorded-data replay on the development CPU with SQLite WAL persistence. "
        "Replay throughput does **not** represent physical hardware sensor acquisition rates.",
        "",
        "| Scenario | Records | Valid Preds | Rejected | Alerts | Inf Median (ms) | E2E Median (ms) | E2E P95 (ms) | Replay Rec/s | Peak Traced MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in bench_df.iterrows():
        lines.append(
            f"| `{row['scenario_id']}` | {int(row['records_processed'])} | {int(row['predictions_generated'])} | "
            f"{int(row['windows_rejected'])} | {int(row['alerts_generated'])} | {row['inference_median_ms']:.3f} | "
            f"{row['end_to_end_median_ms']:.3f} | {row['end_to_end_p95_ms']:.3f} | "
            f"{row['replay_records_per_second']:.2f} | {row['tracemalloc_peak_mb']:.2f} |"
        )
    lines.append("")
    (out / "runtime_performance.md").write_text("\n".join(lines), encoding="utf-8")
    return summary_payload


if __name__ == "__main__":
    res = run_phase5_scenarios_and_benchmarks()
    print(json.dumps({k: v for k, v in res.items() if k != "scenarios"}, indent=2))
