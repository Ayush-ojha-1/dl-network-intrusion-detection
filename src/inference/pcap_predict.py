"""Wireshark PCAP/PCAPNG feature extraction and live anomaly scoring using trained Stage-1/Stage-2 models."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scapy.all import ARP, ICMP, IP, LLC, TCP, UDP, IPv6, PcapReader

from src.data.preprocess import apply_signed_log1p
from src.models.autoencoders import build_neural_model
from src.models.stacker import (
    _apply_zscore,
    _build_fused_representation,
    _compute_ecdf_scores,
)

NEURAL_MODELS = ("res_ae", "dae", "mlp_ae", "vae")
DEFAULT_MODEL_ROOT = Path(".")


def _packet_to_dict(pkt: Any) -> dict[str, Any]:
    """Extract lightweight numerical/protocol metadata from a single Scapy packet."""
    ts = float(pkt.time)
    pkt_len = float(len(pkt))
    proto_num = 0.0
    ttl = 0.0
    hdr_len = 0.0
    src_ip = "N/A"
    dst_ip = "N/A"
    is_ipv = 0.0
    is_llc = 1.0 if pkt.haslayer(LLC) else 0.0
    is_arp = 1.0 if pkt.haslayer(ARP) else 0.0
    is_icmp = 1.0 if pkt.haslayer(ICMP) else 0.0
    is_igmp = 0.0
    is_tcp = 0.0
    is_udp = 0.0
    is_http = 0.0
    is_https = 0.0
    is_dns = 0.0
    is_ssh = 0.0
    is_dhcp = 0.0

    fin = syn = rst = psh = ack = ece = cwr = 0.0

    if pkt.haslayer(IP):
        ip = pkt[IP]
        is_ipv = 1.0
        src_ip = str(ip.src)
        dst_ip = str(ip.dst)
        proto_num = float(ip.proto)
        ttl = float(ip.ttl)
        hdr_len = float((ip.ihl or 5) * 4)
        if ip.proto == 2:
            is_igmp = 1.0
    elif pkt.haslayer(IPv6):
        ip6 = pkt[IPv6]
        is_ipv = 1.0
        src_ip = str(ip6.src)
        dst_ip = str(ip6.dst)
        proto_num = float(ip6.nh)
        ttl = float(ip6.hlim)
        hdr_len = 40.0
    elif pkt.haslayer(ARP):
        arp = pkt[ARP]
        src_ip = str(arp.psrc)
        dst_ip = str(arp.pdst)

    sport = dport = -1
    if pkt.haslayer(TCP):
        tcp = pkt[TCP]
        is_tcp = 1.0
        sport, dport = int(tcp.sport), int(tcp.dport)
        hdr_len += float((tcp.dataofs or 5) * 4)
        flags = int(tcp.flags)
        fin = 1.0 if flags & 0x01 else 0.0
        syn = 1.0 if flags & 0x02 else 0.0
        rst = 1.0 if flags & 0x04 else 0.0
        psh = 1.0 if flags & 0x08 else 0.0
        ack = 1.0 if flags & 0x10 else 0.0
        ece = 1.0 if flags & 0x40 else 0.0
        cwr = 1.0 if flags & 0x80 else 0.0
    elif pkt.haslayer(UDP):
        udp = pkt[UDP]
        is_udp = 1.0
        sport, dport = int(udp.sport), int(udp.dport)
        hdr_len += 8.0

    ports = {sport, dport}
    if 80 in ports or 8080 in ports:
        is_http = 1.0
    if 443 in ports:
        is_https = 1.0
    if 53 in ports:
        is_dns = 1.0
    if 22 in ports:
        is_ssh = 1.0
    if 67 in ports or 68 in ports:
        is_dhcp = 1.0

    main_proto = "OTHER"
    if is_icmp:
        main_proto = "ICMP"
    elif is_arp:
        main_proto = "ARP"
    elif is_dns:
        main_proto = "DNS"
    elif is_https:
        main_proto = "HTTPS"
    elif is_http:
        main_proto = "HTTP"
    elif is_ssh:
        main_proto = "SSH"
    elif is_tcp:
        main_proto = "TCP"
    elif is_udp:
        main_proto = "UDP"

    return {
        "ts": ts,
        "len": pkt_len,
        "hdr_len": hdr_len,
        "proto_num": proto_num,
        "ttl": ttl,
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "main_proto": main_proto,
        "fin": fin,
        "syn": syn,
        "rst": rst,
        "psh": psh,
        "ack": ack,
        "ece": ece,
        "cwr": cwr,
        "http": is_http,
        "https": is_https,
        "dns": is_dns,
        "ssh": is_ssh,
        "tcp": is_tcp,
        "udp": is_udp,
        "dhcp": is_dhcp,
        "arp": is_arp,
        "icmp": is_icmp,
        "igmp": is_igmp,
        "ipv": is_ipv,
        "llc": is_llc,
    }


def extract_windows_from_pcap(
    pcap_path: Path | str,
    feature_names: list[str],
    window_size: int = 10,
    max_packets: int | None = 50_000,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Stream packets from a PCAP/PCAPNG file and aggregate into CICIoMT2024-style windows."""
    start = time.perf_counter()
    buffer: list[dict[str, Any]] = []
    feat_rows: list[list[float]] = []
    meta_rows: list[dict[str, Any]] = []
    proto_counts: Counter[str] = Counter()
    total_packets = 0

    def _flush(win: list[dict[str, Any]], win_idx: int) -> None:
        n = len(win)
        lens = np.array([p["len"] for p in win], dtype=np.float64)
        times = np.array([p["ts"] for p in win], dtype=np.float64)
        dur_sec = max(float(times[-1] - times[0]), 1e-6)
        rate = n / dur_sec
        iats = np.diff(times) if n > 1 else np.array([0.0], dtype=np.float64)
        # Convert average IAT to approximate CICIoMT2024 scale
        iat_mean = float(np.mean(np.maximum(iats, 0.0))) * 1e6

        mean_len = float(np.mean(lens))
        std_len = float(np.std(lens))
        var_len = float(np.var(lens))
        half = max(n // 2, 1)
        m1 = float(np.mean(lens[:half]))
        m2 = float(np.mean(lens[half:])) if n > half else m1
        magnitude = math.sqrt(max(m1 + m2, 0.0))
        radius = math.sqrt(max(var_len * 2.0, 0.0))
        if n > 2:
            cov_val = float(np.cov(lens[:-1], lens[1:])[0, 1])
            if not math.isfinite(cov_val):
                cov_val = 0.0
        else:
            cov_val = 0.0

        fmap = {
            "Header_Length": float(np.mean([p["hdr_len"] for p in win])),
            "Protocol Type": float(np.mean([p["proto_num"] for p in win])),
            "Duration": float(np.mean([p["ttl"] for p in win])),
            "Rate": float(rate),
            "Srate": float(rate),
            "fin_flag_number": float(np.mean([p["fin"] for p in win])),
            "syn_flag_number": float(np.mean([p["syn"] for p in win])),
            "rst_flag_number": float(np.mean([p["rst"] for p in win])),
            "psh_flag_number": float(np.mean([p["psh"] for p in win])),
            "ack_flag_number": float(np.mean([p["ack"] for p in win])),
            "ece_flag_number": float(np.mean([p["ece"] for p in win])),
            "cwr_flag_number": float(np.mean([p["cwr"] for p in win])),
            "ack_count": float(np.sum([p["ack"] for p in win])),
            "syn_count": float(np.sum([p["syn"] for p in win])),
            "fin_count": float(np.sum([p["fin"] for p in win])),
            "rst_count": float(np.sum([p["rst"] for p in win])),
            "HTTP": float(np.mean([p["http"] for p in win])),
            "HTTPS": float(np.mean([p["https"] for p in win])),
            "DNS": float(np.mean([p["dns"] for p in win])),
            "SSH": float(np.mean([p["ssh"] for p in win])),
            "TCP": float(np.mean([p["tcp"] for p in win])),
            "UDP": float(np.mean([p["udp"] for p in win])),
            "DHCP": float(np.mean([p["dhcp"] for p in win])),
            "ARP": float(np.mean([p["arp"] for p in win])),
            "ICMP": float(np.mean([p["icmp"] for p in win])),
            "IGMP": float(np.mean([p["igmp"] for p in win])),
            "IPv": float(np.mean([p["ipv"] for p in win])),
            "LLC": float(np.mean([p["llc"] for p in win])),
            "Tot sum": float(np.sum(lens)),
            "Min": float(np.min(lens)),
            "Max": float(np.max(lens)),
            "AVG": mean_len,
            "Std": std_len,
            "Tot size": mean_len,
            "IAT": iat_mean,
            "Number": float(n),
            "Magnitue": magnitude,
            "Radius": radius,
            "Covariance": cov_val,
            "Variance": var_len,
            "Weight": float(n * (n + 1)),
        }
        feat_rows.append([fmap.get(name, 0.0) for name in feature_names])

        top_pair = Counter(f"{p['src_ip']} → {p['dst_ip']}" for p in win).most_common(1)[0][0]
        top_proto = Counter(p["main_proto"] for p in win).most_common(1)[0][0]
        icmp_cnt = int(sum(p["icmp"] for p in win))
        meta_rows.append(
            {
                "Window": win_idx,
                "Time_Sec": round(float(times[0]), 3),
                "Top_Flow": top_pair,
                "Protocol": top_proto,
                "Packets": n,
                "ICMP_Packets": icmp_cnt,
                "Avg_Pkt_Bytes": round(mean_len, 1),
                "Rate_pps": round(float(rate), 1),
            }
        )

    win_idx = 0
    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            d = _packet_to_dict(pkt)
            buffer.append(d)
            proto_counts[d["main_proto"]] += 1
            total_packets += 1
            if len(buffer) >= window_size:
                _flush(buffer, win_idx)
                win_idx += 1
                buffer.clear()
            if max_packets is not None and total_packets >= max_packets:
                break

    if buffer and len(buffer) >= max(2, window_size // 2):
        _flush(buffer, win_idx)

    X_raw = np.array(feat_rows, dtype=np.float32) if feat_rows else np.empty((0, len(feature_names)), dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)
    if not meta_df.empty:
        t0 = float(meta_df["Time_Sec"].min())
        meta_df["Elapsed_Sec"] = (meta_df["Time_Sec"] - t0).round(2)

    info = {
        "total_packets_parsed": total_packets,
        "total_windows": len(feat_rows),
        "window_size": window_size,
        "parse_time_sec": round(time.perf_counter() - start, 2),
        "protocol_counts": dict(proto_counts),
    }
    return X_raw, meta_df, info


def load_iomt_inference_bundle(
    repo_root: Path | str = DEFAULT_MODEL_ROOT,
    seed: int = 42,
) -> dict[str, Any]:
    """Load saved CICIoMT2024 scaler, feature list, thresholds, and trained Stage-1 weights."""
    root = Path(repo_root)
    proc_dir = root / "data" / "processed" / "iomt"
    art_dir = root / "artifacts" / "stage1" / "iomt"
    res_dir = root / "results"

    features = json.loads((proc_dir / "features.json").read_text(encoding="utf-8"))
    scaler_obj = joblib.load(proc_dir / "scaler.joblib")
    scaler = scaler_obj["scaler"] if isinstance(scaler_obj, dict) else scaler_obj

    s1_metrics = json.loads((res_dir / f"iomt_stage1_seed{seed}.json").read_text(encoding="utf-8"))
    models: dict[str, Any] = {}
    val_stats: dict[str, tuple[float, float]] = {}

    for name in NEURAL_MODELS:
        ckpt = art_dir / f"{name}_seed{seed}.pt"
        if not ckpt.exists():
            continue
        mdl = build_neural_model(name, input_dim=len(features), latent_dim=16)
        mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
        mdl.eval()
        models[name] = mdl

        val_sc_path = art_dir / f"{name}_val_scores_seed{seed}.npy"
        if val_sc_path.exists():
            vsc = np.load(val_sc_path)
            val_stats[name] = (float(np.mean(vsc)), float(np.std(vsc)) + 1e-8)

    s2_thresholds: dict[str, dict[str, float]] = {}
    s2_path = res_dir / f"iomt_stage2_seed{seed}.json"
    if s2_path.exists():
        s2_metrics = json.loads(s2_path.read_text(encoding="utf-8"))
        if "mean_zscore" in s2_metrics.get("models", {}):
            s2_thresholds = s2_metrics["models"]["mean_zscore"]["metrics"]["thresholds"]

    final_bundle = None
    final_path = root / "artifacts" / "final" / "iomt" / f"final_stack_bundle_seed{seed}.joblib"
    if final_path.exists():
        final_bundle = joblib.load(final_path)

    return {
        "features": features,
        "scaler": scaler,
        "models": models,
        "val_stats": val_stats,
        "s1_thresholds": {
            k: v["metrics"]["thresholds"]
            for k, v in s1_metrics.get("models", {}).items()
        },
        "s2_thresholds": s2_thresholds,
        "final_bundle": final_bundle,
    }


def score_pcap(
    pcap_path: Path | str,
    bundle: dict[str, Any],
    model_name: str = "res_ae",
    percentile: str = "p95",
    window_size: int = 10,
    max_packets: int | None = 50_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run end-to-end PCAP parsing, scaling, anomaly scoring, and alert classification."""
    X_raw, meta_df, parse_info = extract_windows_from_pcap(
        pcap_path=pcap_path,
        feature_names=bundle["features"],
        window_size=window_size,
        max_packets=max_packets,
    )
    if len(X_raw) == 0:
        return meta_df, {**parse_info, "anomaly_count": 0, "anomaly_rate_pct": 0.0, "threshold": 0.0}

    X_log = apply_signed_log1p(X_raw)
    X_scaled = np.clip(bundle["scaler"].transform(X_log), -10.0, 10.0).astype(np.float32)

    t0 = time.perf_counter()
    extra_cols: dict[str, np.ndarray] = {}
    if model_name == "final_stacked_nids" and bundle.get("final_bundle") is not None:
        fb = bundle["final_bundle"]
        s1_scores: dict[str, np.ndarray] = {}
        s1_latents: dict[str, np.ndarray] = {}
        s1_scores["pca"], _ = fb["pca_model"].predict_scores(X_scaled)
        s1_scores["iforest"], _ = fb["iforest_model"].predict_scores(X_scaled)
        for nm in sorted(bundle["models"].keys()):
            sc, lat, _ = bundle["models"][nm].predict_scores_and_latents(X_scaled, device="cpu")
            s1_scores[nm] = sc
            s1_latents[nm] = lat

        Z_x = _apply_zscore(s1_scores, fb["z_params"])
        F_x = _build_fused_representation(s1_scores, s1_latents, fb["z_params"], fb["latent_stats"])
        diff = F_x - fb["mahal_mu"]
        mahal = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, fb["mahal_prec"], diff), 0.0)).astype(np.float32)

        s2_scores = {
            "mean_zscore": Z_x.mean(axis=1).astype(np.float32),
            "rank_mean": np.column_stack(
                [_compute_ecdf_scores(fb["s1_ecdf_refs"][nm], s1_scores[nm]) for nm in sorted(s1_scores)]
            ).mean(axis=1).astype(np.float32),
            "latent_iforest": -fb["latent_iso"].decision_function(F_x).astype(np.float32),
            "latent_mahalanobis": mahal,
        }
        if "s2_z_params" in fb:
            s2_zp = fb["s2_z_params"]
            scores = np.column_stack(
                [np.clip((s2_scores[nm] - s2_zp[nm][0]) / s2_zp[nm][1], -50.0, 50.0) for nm in fb["final_components"]]
            ).mean(axis=1).astype(np.float32)
        else:
            scores = np.column_stack(
                [_compute_ecdf_scores(fb["s2_ecdf_refs"][nm], s2_scores[nm]) for nm in fb["final_components"]]
            ).mean(axis=1).astype(np.float32)
        threshold = float(fb["final_thresholds"].get(percentile, 2.0))

        for nm in sorted(s1_scores):
            extra_cols[f"S1_{nm}"] = np.round(s1_scores[nm], 3)
        for nm in fb["final_components"]:
            extra_cols[f"S2_{nm}"] = np.round(s2_scores[nm], 3)
    elif model_name == "mean_zscore":
        z_cols = []
        for nm, mdl in sorted(bundle["models"].items()):
            sc, _, _ = mdl.predict_scores_and_latents(X_scaled, device="cpu")
            mu, sigma = bundle["val_stats"].get(nm, (0.0, 1.0))
            z_cols.append(np.clip((sc - mu) / sigma, -20.0, 20.0))
        scores = np.mean(np.column_stack(z_cols), axis=1).astype(np.float32)
        threshold = float(bundle["s2_thresholds"].get(percentile, {}).get("threshold", 2.0))
    else:
        mdl = bundle["models"][model_name]
        scores, _, _ = mdl.predict_scores_and_latents(X_scaled, device="cpu")
        threshold = float(bundle["s1_thresholds"][model_name][percentile]["threshold"])

    infer_ms = (time.perf_counter() - t0) * 1000.0
    is_anomaly = scores > threshold

    result_df = meta_df.copy()
    result_df["Anomaly_Score"] = np.round(scores, 4)
    result_df["Threshold"] = round(threshold, 4)
    result_df["Verdict"] = np.where(is_anomaly, "ANOMALY", "NORMAL")
    for k, arr in extra_cols.items():
        result_df[k] = arr

    summary = {
        **parse_info,
        "model_name": model_name,
        "percentile": percentile,
        "threshold": round(threshold, 4),
        "inference_time_ms": round(infer_ms, 2),
        "normal_count": int((~is_anomaly).sum()),
        "anomaly_count": int(is_anomaly.sum()),
        "anomaly_rate_pct": round(float(is_anomaly.mean() * 100.0), 2),
        "peak_score": round(float(np.max(scores)), 4),
        "median_score": round(float(np.median(scores)), 4),
        "icmp_windows": int((result_df["ICMP_Packets"] > 0).sum()),
        "icmp_flagged": int(((result_df["ICMP_Packets"] > 0) & is_anomaly).sum()),
    }
    return result_df, summary

