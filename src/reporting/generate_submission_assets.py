"""Generate genuine figures, poster (PNG/PDF), and presentation PDFs from saved Phase 1-7 outputs."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _box(ax, x, y, w, h, text, *, fc="#1e293b", ec="#38bdf8", tc="white", fs=9):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.6,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold")


def _arrow(ax, x1, y1, x2, y2, color="#94a3b8"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1.6))


def generate_architecture_and_data_figures(fig_dir: Path, root: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Complete Dual-Mode System Architecture
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("IRON Dual-Mode Edge-AI Transformer Monitoring Architecture", fontsize=13, fontweight="bold")
    _box(ax, 0.04, 0.72, 0.24, 0.16, "Mode A: Recorded Replay\n(5 Kaggle CSVs / 17,647 eligible)")
    _box(ax, 0.04, 0.44, 0.24, 0.16, "Mode B: ESP32 Acquisition\n(CRC-16 Serial; synthetic_test verified,\nreal_hardware pending)", fc="#1f2937", ec="#f59e0b")
    _box(ax, 0.34, 0.58, 0.18, 0.16, "Unified MeasurementEvent\n& Compatibility Guard")
    _box(ax, 0.56, 0.58, 0.18, 0.16, "Vector Preprocessing\n& Edge Inference\n(numpy_fp32: 0.071 ms)")
    _box(ax, 0.78, 0.58, 0.18, 0.16, "Reliability & OOD\n(Mahalanobis 0.397 ms,\nEntropy, Abstention)")
    _box(ax, 0.34, 0.20, 0.24, 0.16, "Temporal Smoothing\n& Rule-Based Alert Manager")
    _box(ax, 0.66, 0.20, 0.26, 0.16, "SQLite WAL (Schema v2)\n+ 11-Page Monitoring Console")
    _arrow(ax, 0.28, 0.80, 0.34, 0.68)
    _arrow(ax, 0.28, 0.52, 0.34, 0.64)
    _arrow(ax, 0.52, 0.66, 0.56, 0.66)
    _arrow(ax, 0.74, 0.66, 0.78, 0.66)
    _arrow(ax, 0.87, 0.58, 0.46, 0.36)
    _arrow(ax, 0.58, 0.28, 0.66, 0.28)
    fig.tight_layout(); fig.savefig(fig_dir / "fig01_system_architecture.png", dpi=180); plt.close(fig)

    # 2. Chronological Split & Positive Class Distribution (Actual Data)
    manifest = json.loads((root / "reports" / "paired_population_manifest.json").read_text(encoding="utf-8"))
    splits = ["train", "validation", "test"]
    totals = [manifest["split_summary"][s]["rows"] for s in splits]
    positives = [manifest["split_summary"][s]["positive"] for s in splits]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.bar(splits, totals, color=["#3b82f6", "#0ea5e9", "#1d4ed8"])
    ax1.set_title("Quality-Eligible Paired Rows by Chronological Split")
    ax1.set_ylabel("Row Count (Total = 17,647)")
    for i, v in enumerate(totals):
        ax1.text(i, v + 250, f"{v:,}", ha="center", fontweight="bold")
    ax2.bar(splits, positives, color=["#ef4444", "#f97316", "#dc2626"])
    ax2.set_title("Recorded OTI Alarm/Trip Positives (Total = 56)")
    ax2.set_ylabel("Positive Row Count")
    for i, v in enumerate(positives):
        ax2.text(i, v + 0.6, str(v), ha="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig02_split_and_class_distribution.png", dpi=180); plt.close(fig)

    # 3. Copy genuine Phase 2-6 figures into final_submission/figures/
    copies = {
        "reports/figures/sampling_interval_frequencies.png": "fig03_sampling_intervals.png",
        "reports/experiments/figures/model_comparison_bar.png": "fig04_model_comparison_bar.png",
        "reports/experiments/figures/fusion_improvement.png": "fig05_fusion_improvement.png",
        "reports/experiments/figures/confusion_electrical_only_logistic_regression.png": "fig06_confusion_electrical_lr.png",
        "reports/experiments/figures/confusion_thermal_only_logistic_regression.png": "fig07_confusion_thermal_lr.png",
        "reports/experiments/figures/confusion_multimodal_logistic_regression.png": "fig08_confusion_multimodal_lr.png",
        "reports/phase4/explainability/global_permutation_importance.png": "fig09_global_permutation_importance.png",
        "reports/phase4/explainability/exact_linear_shapley_summary.png": "fig10_exact_linear_shapley.png",
        "reports/phase4/explainability/feature_correlation_heatmap.png": "fig11_correlation_heatmap.png",
        "reports/phase4/robustness/noise_vs_performance.png": "fig12_noise_robustness.png",
        "reports/phase4/robustness/sensor_dropout_comparison.png": "fig13_sensor_dropout.png",
        "reports/phase4/uncertainty/reliability_diagram_uncalibrated.png": "fig14_calibration_diagram.png",
        "reports/phase4/uncertainty/entropy_distribution.png": "fig15_entropy_distribution.png",
        "reports/phase4/ood_detection/ood_score_distribution.png": "fig16_ood_distribution.png",
        "reports/phase4/distribution_shift/top_shifted_features_psi.png": "fig17_distribution_shift_psi.png",
        "reports/phase6/figures/backend_latency_comparison.png": "fig18_edge_latency_comparison.png",
        "reports/phase6/figures/model_size_comparison.png": "fig19_edge_size_comparison.png",
        "reports/phase6/figures/latency_vs_macro_f1.png": "fig20_latency_vs_macro_f1.png",
    }
    for src_rel, dst_name in copies.items():
        src_p = root / src_rel
        if src_p.is_file():
            shutil.copy2(src_p, fig_dir / dst_name)


def generate_academic_poster(poster_dir: Path, root: Path) -> None:
    poster_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(22, 15), facecolor="#f8fafc")
    gs = fig.add_gridspec(4, 3, height_ratios=[0.5, 1.1, 1.1, 0.85], hspace=0.42, wspace=0.30, left=0.03, right=0.97, top=0.96, bottom=0.03)

    # Header banner
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor("#0f172a"); ax_hdr.set_xticks([]); ax_hdr.set_yticks([])
    ax_hdr.text(0.5, 0.65, "Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements",
                ha="center", va="center", color="white", fontsize=22, fontweight="bold")
    ax_hdr.text(0.5, 0.25, "Replay-Validated Research Prototype & Edge Deployment Package | [Institution / Author Placeholders] | Source: Kaggle Distributed Transformer Monitoring",
                ha="center", va="center", color="#93c5fd", fontsize=12)

    # Column 1: Problem, Dataset, Architecture
    ax1 = fig.add_subplot(gs[1, 0]); ax1.axis("off")
    ax1.set_title("1. Problem, Dataset & Research Question", fontsize=13, fontweight="bold", loc="left", color="#0f172a")
    ax1.text(0.0, 0.95,
             "• Research Question: Does fusing electrical + thermal-condition\n"
             "  telemetry improve transformer OTI alarm/trip classification over\n"
             "  single modalities at practical edge cost?\n"
             "• Dataset: 5 Kaggle CSVs (Jun 2019–Apr 2020, ~15-min median)\n"
             "  18,324 paired rows -> 17,647 quality-eligible (56 positives).\n"
             "• Chronological Splits: Train 869 (23 pos), Val 2,216 (3 pos),\n"
             "  Test 14,562 (30 pos). Zero random row splitting.\n"
             "• Leakage Guard: Excluded OTI_A, OTI_T, OTI proxy, MOG_A.\n"
             "• Units & Target: Negative = no recorded alarm/trip (not verified\n"
             "  healthy). Physical units undocumented in Kaggle card.",
             va="top", fontsize=10, color="#1e293b", linespacing=1.45)

    # Column 2: Multimodal Comparison Chart (Real Data)
    ax2 = fig.add_subplot(gs[1, 1])
    comp = pd.read_csv(root / "reports/experiments/model_comparison.csv")
    piv = comp.pivot(index="model", columns="modality", values="test_macro_f1")[["electrical_only", "thermal_only", "multimodal"]]
    piv.index = ["dummy", "hist_gb", "lin_svm", "log_reg", "rf"]
    piv.plot(kind="bar", ax=ax2, color=["#64748b", "#0284c7", "#f59e0b"])
    ax2.set_title("2. Paired Test Macro-F1 (n=14,562, 30 Pos)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Test Macro-F1 (Descriptive)")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=15, labelsize=9)
    ax2.legend(fontsize=8, loc="upper left")

    # Column 3: Edge Benchmark Chart (Real Data)
    ax3 = fig.add_subplot(gs[1, 2])
    bench = pd.read_csv(root / "reports/phase6/benchmark_results.csv")
    short_names = [b.replace("torchscript_", "torch_").replace("_dynamic", "") for b in bench["backend"]]
    ax3.barh(short_names, bench["warm_median_ms"], color="#0ea5e9")
    ax3.set_xlim(0, max(bench["warm_median_ms"]) * 1.25)
    ax3.set_title("3. Workstation CPU Latency (ms)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Warm Median Latency (ms) [Dev CPU, not Pi 5]")
    for i, v in enumerate(bench["warm_median_ms"]):
        ax3.text(v + 0.03, i, f"{v:.3f} ms", va="center", fontsize=8)

    # Row 2: Findings, Robustness & Reliability
    ax4 = fig.add_subplot(gs[2, 0]); ax4.axis("off")
    ax4.set_title("4. Explainability & Robustness Findings", fontsize=13, fontweight="bold", loc="left", color="#0f172a")
    ax4.text(0.0, 0.95,
             "• Multimodal Deterioration (H0): Naive concatenation of 42\n"
             "  electrical features + 3 thermal features collapsed test Macro-F1\n"
             "  (LR: 0.840 -> 0.499; Linear SVM: 0.904 -> 0.499) due to\n"
             "  23-positive sparsity + cumulative kWh/load regime shift.\n"
             "• Attribution (Thermal LR): OLI (-2.06) & ATI (-1.30) dominate;\n"
             "  WTI is binary {0,1} and constant 0.0 in train/validation.\n"
             "• Sensor Dropout Hazard: Median imputation on total thermal\n"
             "  loss caused 100% false-positive rate (Macro-F1 0.0014).\n"
             "  Explicit NaN abstention (INCOMPLETE_INPUT) is mandatory.\n"
             "• OOD != Fault: IsolationForest flagged 46.7% thermal & 100%\n"
             "  multimodal validation rows due to load/kWh drift.",
             va="top", fontsize=10, color="#1e293b", linespacing=1.45)

    ax5 = fig.add_subplot(gs[2, 1])
    img_rob = plt.imread(root / "reports/phase4/robustness/noise_vs_performance.png")
    ax5.imshow(img_rob); ax5.axis("off")
    ax5.set_title("5. Controlled Noise Robustness (Validation)", fontsize=12, fontweight="bold")

    ax6 = fig.add_subplot(gs[2, 2])
    img_shift = plt.imread(root / "reports/phase4/distribution_shift/top_shifted_features_psi.png")
    ax6.imshow(img_shift); ax6.axis("off")
    ax6.set_title("6. Temporal Covariate Shift (Train vs Val PSI)", fontsize=12, fontweight="bold")

    # Row 3: Replay, Hardware Readiness & Conclusions
    ax7 = fig.add_subplot(gs[3, :2]); ax7.axis("off")
    ax7.set_title("7. Operational Replay, Edge Package & Safety Boundary", fontsize=13, fontweight="bold", loc="left", color="#0f172a")
    ax7.text(0.0, 0.92,
             "• Replay & Alerts (Phase 5): Sequential controller processed 4 scenarios (115 records, 112 valid predictions, 3 rejected conflicts,\n"
             "  28 traceable alerts persisted to SQLite WAL). Vectorized Mahalanobis OOD (0.397 ms) + PrecomputedStandardizer (0.008 ms)\n"
             "  eliminated Phase 5 IsolationForest (41.6–120 ms) bottleneck. Pure-NumPy FP32 artifact: 2,516 B, 1.000 agreement, 0.071 ms median.\n"
             "• Hardware Status (Phase 7): Modular ESP32 PlatformIO firmware (CRC-16/CCITT) & Pi 5 service bundle prepared; physical devices\n"
             "  not connected locally (0 real_hardware rows). Domain compatibility guard blocks running Kaggle OTI weights on bench sensors.\n"
             "• Safety Disclaimer: Academic research prototype only; NOT a certified transformer protection relay.",
             va="top", fontsize=10, color="#1e293b", linespacing=1.45)

    ax8 = fig.add_subplot(gs[3, 2]); ax8.axis("off")
    ax8.set_title("8. Key References (Verified)", fontsize=13, fontweight="bold", loc="left", color="#0f172a")
    ax8.text(0.0, 0.92,
             "[1] IEEE Std C57.91-2011 (DOI:10.1109/IEEESTD.2012.6166928)\n"
             "[2] Putchala, Kaggle Distributed Transformer Monitoring v1\n"
             "[3] Pedregosa et al., Scikit-learn, JMLR, 2011\n"
             "[4] Liu et al., Isolation Forest, IEEE ICDM, 2008\n"
             "[5] Lundberg & Lee, SHAP, NeurIPS, 2017\n"
             "[6] Guo et al., Calibration, ICML, 2017",
             va="top", fontsize=9.5, color="#1e293b", linespacing=1.45)

    fig.savefig(poster_dir / "academic_poster.png", dpi=180)
    fig.savefig(poster_dir / "academic_poster.pdf")
    plt.close(fig)


def render_markdown_slides_to_pdf(md_text: str, pdf_path: Path) -> None:
    """Render each `## Slide ...` section of a slide deck markdown into clean PDF slides."""
    sections = [s.strip() for s in md_text.split("\n---\n") if s.strip()]
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for sec in sections:
            lines = sec.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else "Slide"
            body = "\n".join(lines[1:]).strip()
            # Keep speaker notes concise on visual slide by trimming after **Speaker Notes:**
            visual_body = body.split("**Speaker Notes:**")[0].strip()
            fig, ax = plt.subplots(figsize=(11, 6.2), facecolor="#0f172a")
            ax.set_facecolor("#0f172a"); ax.axis("off")
            ax.text(0.04, 0.90, title, color="#38bdf8", fontsize=17, fontweight="bold", va="top", wrap=True)
            ax.plot([0.04, 0.96], [0.83, 0.83], color="#334155", lw=1.5, transform=ax.transAxes)
            ax.text(0.04, 0.78, visual_body, color="#e2e8f0", fontsize=11, va="top", linespacing=1.45, wrap=True)
            ax.text(0.04, 0.03, "IRON Edge-AI Transformer Monitoring Research Prototype | Verified Project Outputs Only", color="#64748b", fontsize=8.5)
            pdf.savefig(fig, facecolor="#0f172a")
            plt.close(fig)
