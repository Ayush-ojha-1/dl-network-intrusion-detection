"""Interactive SOC Web Dashboard for live Wireshark PCAP/PCAPNG anomaly detection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.inference.cicids_pcap import load_cicids_inference_bundle, score_cicids_pcap

st.set_page_config(
    page_title="Zero-Day NIDS — Live PCAP Analyzer",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1B365D 0%, #274C77 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.1rem;
    }
    .hero-box h1 { margin: 0; font-size: 1.75rem; color: #FFFFFF; }
    .hero-box p { margin: 0.35rem 0 0 0; color: #DCE6F2; font-size: 0.95rem; }
    </style>
    <div class="hero-box">
        <h1>🛡️ Zero-Day Network Intrusion Detector — Live Wireshark Analyzer</h1>
        <p>Upload any Wireshark <b>.pcap / .pcapng</b> capture to score traffic windows with trained One-Class Deep Autoencoders (Stage 1) &amp; Leak-Free Ensemble (Stage 2).</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained CIC-IDS2017 ZeroDayStackedNIDS & scaler...")
def _get_bundle():
    return load_cicids_inference_bundle(Path("."), seed=42)


try:
    bundle = _get_bundle()
except Exception as exc:
    st.error(f"Could not load local CIC-IDS2017 model artifacts: {exc}")
    st.stop()

if bundle is None:
    st.error("CIC-IDS2017 model artifacts not found in `artifacts/stage1/in_domain/`.")
    st.stop()

use_cicids = True
available_models = []
if bundle.get("final_bundle") is not None:
    available_models.append("final_stacked_nids")
available_models.extend(list(bundle["models"].keys()))


def _fmt_model(m: str) -> str:
    if m == "final_stacked_nids":
        return "ZeroDayStackedNIDS (Final Dual-View Stack)"
    return f"{m} (Stage 1)"


with st.sidebar:
    st.header("⚙️ Detection Settings")
    model_name = st.selectbox(
        "Model",
        options=available_models,
        index=0,
        format_func=_fmt_model,
    )
    threshold_mode = st.radio(
        "Threshold Calibration Mode",
        options=["Adaptive Local Baseline (This Capture)", "Lab Baseline (CIC-IDS2017)"],
        index=0,
        help="Adaptive calibrates τ to this capture's own traffic so local bursts stand out despite lab-to-Wi-Fi domain shift.",
    )
    percentile = st.select_slider(
        "Threshold Percentile",
        options=["p95", "p96", "p97", "p98", "p99"],
        value="p95",
        help="p95 = most sensitive (~5% target FPR); p99 = strictest (~1% target FPR).",
    )
    max_packets = st.slider("Max Packets to Scan", min_value=2000, max_value=50000, value=25000, step=2000)
    st.divider()
    st.caption(
        "Model trained strictly on **Benign** CIC-IDS2017 Enterprise IT traffic "
        "(71 bidirectional 5-tuple flow features). No packet payloads are inspected."
    )

default_live = Path("data/Live/real_traffic.pcapng")

col_up, col_demo = st.columns([3, 1])
with col_up:
    uploaded = st.file_uploader(
        "Upload a Wireshark capture (.pcap or .pcapng)",
        type=["pcap", "pcapng"],
    )
with col_demo:
    st.write("")
    st.write("")
    use_local = st.button(
        "📂 Analyze Local real_traffic.pcapng",
        disabled=not default_live.exists(),
        use_container_width=True,
    )

target_path: Path | None = None
tmp_file_path: Path | None = None
source_label = ""

if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".pcapng"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_file_path = Path(tmp.name)
    target_path = tmp_file_path
    source_label = uploaded.name
elif use_local or (default_live.exists() and "ran_default" not in st.session_state):
    st.session_state["ran_default"] = True
    target_path = default_live
    source_label = str(default_live)

if target_path is None:
    st.info("Upload a `.pcap` / `.pcapng` file above (or place one at `data/Live/real_traffic.pcapng`) to start.")
    st.stop()

with st.spinner(f"Parsing packets from `{source_label}` and scoring with `{model_name}`..."):
    df_res, summary = score_cicids_pcap(
        pcap_path=target_path,
        bundle=bundle,
        model_name=model_name,
        percentile=percentile,
        max_packets=max_packets,
    )

if tmp_file_path is not None and tmp_file_path.exists():
    tmp_file_path.unlink(missing_ok=True)

if df_res.empty:
    st.warning("No packet windows could be extracted from this file.")
    st.stop()

lab_threshold = summary["threshold"]
if threshold_mode.startswith("Adaptive"):
    pct_num = int(percentile[1:])
    active_tau = float(np.percentile(df_res["Anomaly_Score"], pct_num))
    df_res["Threshold"] = round(active_tau, 4)
    df_res["Verdict"] = np.where(df_res["Anomaly_Score"] > active_tau, "ANOMALY", "NORMAL")
    summary["threshold"] = round(active_tau, 4)
    summary["normal_count"] = int((df_res["Verdict"] == "NORMAL").sum())
    summary["anomaly_count"] = int((df_res["Verdict"] == "ANOMALY").sum())
    summary["anomaly_rate_pct"] = round(float((df_res["Verdict"] == "ANOMALY").mean() * 100.0), 2)
    summary["icmp_flagged"] = int(((df_res["ICMP_Packets"] > 0) & (df_res["Verdict"] == "ANOMALY")).sum())
    summary["threshold_note"] = f"Adaptive {percentile} = {summary['threshold']} (Lab τ was {lab_threshold})"
else:
    # Linearly interpolate p96/p97 from saved p95 & p98 lab thresholds when needed
    if percentile in ("p96", "p97"):
        fb = bundle.get("final_bundle")
        if model_name == "final_stacked_nids" and fb is not None:
            t95 = float(fb["final_thresholds"].get("p95", lab_threshold))
            t98 = float(fb["final_thresholds"].get("p98", lab_threshold))
        else:
            th_map = bundle.get("s1_thresholds", {}).get(model_name, {})
            t95 = float(th_map.get("p95", {}).get("threshold", lab_threshold))
            t98 = float(th_map.get("p98", {}).get("threshold", lab_threshold))
        alpha = (int(percentile[1:]) - 95) / 3.0
        active_tau = t95 + alpha * (t98 - t95)
        df_res["Threshold"] = round(active_tau, 4)
        df_res["Verdict"] = np.where(df_res["Anomaly_Score"] > active_tau, "ANOMALY", "NORMAL")
        summary["threshold"] = round(active_tau, 4)
        summary["normal_count"] = int((df_res["Verdict"] == "NORMAL").sum())
        summary["anomaly_count"] = int((df_res["Verdict"] == "ANOMALY").sum())
        summary["anomaly_rate_pct"] = round(float((df_res["Verdict"] == "ANOMALY").mean() * 100.0), 2)
        summary["icmp_flagged"] = int(((df_res["ICMP_Packets"] > 0) & (df_res["Verdict"] == "ANOMALY")).sum())
    summary["threshold_note"] = f"Lab {percentile} = {summary['threshold']}"

st.success(
    f"Analyzed **{summary['total_packets_parsed']:,} packets** ({summary['total_windows']:,} windows) "
    f"from `{source_label}` in **{summary['parse_time_sec']}s** parsing + **{summary['inference_time_ms']} ms** inference. "
    f"Active threshold: **{summary['threshold_note']}**."
)

# Identify high-rate UDP flood/burst flows (excludes tiny 3-4 pkt SSDP/broadcast chatter)
is_udp_burst = (df_res["Protocol"] == "UDP") & ((df_res["Packets"] >= 100) | (df_res["Rate_pps"] >= 100))
summary["udp_burst_windows"] = int(is_udp_burst.sum())
summary["udp_burst_flagged"] = int((is_udp_burst & (df_res["Verdict"] == "ANOMALY")).sum())

# KPI Row
k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
k1.metric("Packets Scanned", f"{summary['total_packets_parsed']:,}")
k2.metric("Windows", f"{summary['total_windows']:,}")
k3.metric("Normal", f"{summary['normal_count']:,}")
k4.metric("Flagged", f"{summary['anomaly_count']:,}")
k5.metric("Anomaly Rate", f"{summary['anomaly_rate_pct']:.1f}%")
k6.metric(
    "ICMP Flagged",
    f"{summary['icmp_flagged']} / {summary['icmp_windows']}",
)
k7.metric(
    "UDP Burst Flagged",
    f"{summary['udp_burst_flagged']} / {summary['udp_burst_windows']}",
)

# Chart 1: Timeline
st.subheader("📈 Anomaly Score Timeline Across Capture")
fig_t, ax_t = plt.subplots(figsize=(13, 3.8))
normal_df = df_res[df_res["Verdict"] == "NORMAL"]
anom_df = df_res[df_res["Verdict"] == "ANOMALY"]
icmp_df = df_res[df_res["ICMP_Packets"] > 0]
udp_burst_df = df_res[is_udp_burst]

ax_t.plot(df_res["Window"], df_res["Anomaly_Score"], color="#CBD2D9", linewidth=0.8, alpha=0.7, zorder=1)
ax_t.scatter(normal_df["Window"], normal_df["Anomaly_Score"], c="#2A9D8F", s=10, alpha=0.65, label="NORMAL", zorder=2)
ax_t.scatter(anom_df["Window"], anom_df["Anomaly_Score"], c="#E76F51", s=18, alpha=0.9, label="ANOMALY", zorder=3)
if not icmp_df.empty:
    ax_t.scatter(
        icmp_df["Window"],
        icmp_df["Anomaly_Score"],
        marker="*",
        c="#F4A261",
        edgecolor="#1B365D",
        linewidth=0.6,
        s=120,
        label="ICMP (Ping Burst)",
        zorder=4,
    )
if not udp_burst_df.empty:
    ax_t.scatter(
        udp_burst_df["Window"],
        udp_burst_df["Anomaly_Score"],
        marker="D",
        c="#9B5DE5",
        edgecolor="#1B365D",
        linewidth=0.6,
        s=65,
        label="UDP Burst (Flood)",
        zorder=5,
    )
ax_t.axhline(summary["threshold"], color="#1B365D", linestyle="--", linewidth=1.8, label=f"Threshold τ ({percentile}) = {summary['threshold']}")
y_min = float(min(df_res["Anomaly_Score"].min(), summary["threshold"]))
y_max = float(max(df_res["Anomaly_Score"].max(), summary["threshold"]))
y_span = max(y_max - y_min, 1e-3)
ax_t.set_ylim(y_min - 0.08 * y_span, y_max + 0.14 * y_span)
ax_t.set_xlabel("Traffic Window Index")
ax_t.set_ylabel("Anomaly Score")
ax_t.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=8.5, frameon=True)
ax_t.grid(alpha=0.3)
fig_t.tight_layout(rect=[0, 0, 1, 0.94])
st.pyplot(fig_t)
plt.close(fig_t)

# Chart 2 & 3: Histogram + Protocol breakdown
c_left, c_right = st.columns(2)
with c_left:
    st.subheader("Score Distribution vs. Threshold")
    fig_h, ax_h = plt.subplots(figsize=(6.2, 3.6))
    ax_h.hist(normal_df["Anomaly_Score"], bins=40, alpha=0.6, color="#2A9D8F", label="NORMAL")
    if not anom_df.empty:
        ax_h.hist(anom_df["Anomaly_Score"], bins=40, alpha=0.65, color="#E76F51", label="ANOMALY")
    ax_h.axvline(summary["threshold"], color="#1B365D", linestyle="--", linewidth=1.8, label=f"τ = {summary['threshold']}")
    ax_h.set_xlabel("Anomaly Score")
    ax_h.set_ylabel("Window Count")
    ax_h.legend(fontsize=8.5)
    ax_h.grid(alpha=0.3)
    fig_h.tight_layout()
    st.pyplot(fig_h)
    plt.close(fig_h)

with c_right:
    st.subheader("Captured Protocol Breakdown")
    p_series = pd.Series(summary["protocol_counts"]).sort_values(ascending=True)
    fig_p, ax_p = plt.subplots(figsize=(6.2, 3.6))
    p_series.plot(kind="barh", color="#1B365D", ax=ax_p)
    ax_p.set_xlabel("Packet Count")
    ax_p.grid(axis="x", alpha=0.3)
    fig_p.tight_layout()
    st.pyplot(fig_p)
    plt.close(fig_p)

# Live Ground-Truth Evaluation Section
st.subheader("🎯 Live Capture Evaluation (Accuracy, Precision, Recall & F1)")
st.caption(
    "Raw Wireshark `.pcap`/`.pcapng` files do not contain built-in ground-truth labels. "
    "Mark which flows represent your **actual injected test burst/attack** below to compute exact live metrics."
)

gt_mode = st.radio(
    "Ground-Truth Source",
    options=[
        "Auto-Label ICMP + UDP Bursts (Demo)",
        "Define Custom Test Rule",
        "Upload Labels CSV (Window,True_Label)",
    ],
    horizontal=True,
)

y_true: np.ndarray | None = None
y_pred = (df_res["Verdict"] == "ANOMALY").to_numpy(dtype=np.int64)

if gt_mode == "Auto-Label ICMP + UDP Bursts (Demo)":
    y_true = ((df_res["ICMP_Packets"] > 0) | is_udp_burst).to_numpy(dtype=np.int64)
elif gt_mode == "Define Custom Test Rule":
    g1, g2, g3 = st.columns(3)
    with g1:
        gt_protos = st.multiselect(
            "Attack Protocol(s)",
            options=sorted(df_res["Protocol"].unique().tolist()),
            default=[p for p in ["ICMP"] if p in set(df_res["Protocol"])],
        )
    with g2:
        gt_ip = st.text_input(
            "Target IP filter (optional)",
            value="",
            placeholder="e.g. 172.27.22.134",
            help="Leave blank to match any IP, or enter the IP you ran your test burst against.",
        )
    with g3:
        gt_min_rate = st.number_input(
            "Min Rate (pps) for attack",
            min_value=0.0,
            value=0.0,
            step=10.0,
            help="Set > 0 (e.g. 500) to label only high-rate bursts as ground-truth attacks.",
        )

    mask_proto = df_res["Protocol"].isin(gt_protos) if gt_protos else pd.Series(False, index=df_res.index)
    mask_ip = df_res["Top_Flow"].str.contains(gt_ip.strip(), regex=False) if gt_ip.strip() else pd.Series(True, index=df_res.index)
    mask_rate = df_res["Rate_pps"] >= gt_min_rate if gt_min_rate > 0 else pd.Series(True, index=df_res.index)
    if gt_protos or gt_ip.strip() or gt_min_rate > 0:
        gt_mask = (mask_proto if gt_protos else pd.Series(True, index=df_res.index)) & mask_ip & mask_rate
        y_true = gt_mask.to_numpy(dtype=np.int64)
else:
    gt_file = st.file_uploader("Upload Ground-Truth CSV (`Window,True_Label` with 0=Normal, 1=Attack)", type=["csv"])
    if gt_file is not None:
        gt_df = pd.read_csv(gt_file)
        if {"Window", "True_Label"}.issubset(gt_df.columns):
            merged = df_res[["Window"]].merge(gt_df[["Window", "True_Label"]], on="Window", how="left")
            if merged["True_Label"].isna().any():
                st.warning("Some windows were missing from the CSV; defaulting missing labels to `0` (Normal).")
            y_true = merged["True_Label"].fillna(0).astype(np.int64).to_numpy()
        else:
            st.error("CSV must contain columns `Window` and `True_Label` (0 or 1).")

if y_true is not None:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc * 100:.2f}%")
    m2.metric("Precision", f"{prec * 100:.2f}%")
    m3.metric("Recall", f"{rec * 100:.2f}%")
    m4.metric("F1-Score (Attack)", f"{f1 * 100:.2f}%")
    m5.metric("Macro-F1", f"{mf1 * 100:.2f}%")

    cm_left, cm_right = st.columns([1.1, 1.9])
    with cm_left:
        st.caption(f"Ground-Truth Flows: **{int((y_true == 1).sum())} Attack** | **{int((y_true == 0).sum())} Normal**")
        fig_cm, ax_cm = plt.subplots(figsize=(4.0, 2.9))
        cm = np.array([[tn, fp], [fn, tp]])
        ax_cm.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax_cm.text(j, i, f"{val}", ha="center", va="center", color="white" if val > cm.max() * 0.5 else "#1B365D", fontsize=12, fontweight="bold")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred Normal", "Pred Attack"])
        ax_cm.set_yticklabels(["True Normal", "True Attack"])
        ax_cm.set_title("Confusion Matrix", fontsize=10.5, fontweight="bold")
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)
    with cm_right:
        st.markdown(
            f"- **True Positives (TP):** `{tp}` — real attacks correctly flagged\n"
            f"- **False Positives (FP):** `{fp}` — normal flows mistakenly flagged\n"
            f"- **True Negatives (TN):** `{tn}` — normal flows correctly cleared\n"
            f"- **False Negatives (FN):** `{fn}` — real attacks missed"
        )
else:
    st.info("Select at least one attack rule above (or upload a labels CSV) to compute Accuracy, Precision, Recall, and F1.")

# Table
st.subheader("🔍 Inspected Traffic Windows")
f1, f2, f3, f4 = st.columns([1, 1, 1, 1.5])
with f1:
    only_anom = st.checkbox("Show Anomalies Only", value=False)
with f2:
    only_icmp = st.checkbox("Show ICMP Only", value=False)
with f3:
    only_udp_burst = st.checkbox("Show UDP Bursts Only", value=False)
with f4:
    st.download_button(
        "⬇️ Download Full Alert Report (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name=f"nids_alerts_{model_name}_{percentile}.csv",
        mime="text/csv",
    )

view_df = df_res.copy()
if only_anom:
    view_df = view_df[view_df["Verdict"] == "ANOMALY"]
if only_icmp:
    view_df = view_df[view_df["ICMP_Packets"] > 0]
if only_udp_burst:
    view_df = view_df[is_udp_burst]
view_df = view_df.sort_values("Anomaly_Score", ascending=False)

st.dataframe(view_df.head(300), use_container_width=True, hide_index=True)

st.info(
    "**Domain-Shift Note (Responsible AI):** This model was trained exclusively on Benign **CIC-IDS2017** lab "
    "traffic. Modern laptop/campus Wi-Fi contains newer TLS/QUIC/video bursts whose statistical distribution "
    "differs from the 2017 baseline—so Adaptive Local Baseline calibration shows why SOC alerts require "
    "human-in-the-loop review and local threshold calibration."
)

