"""Bidirectional 5-tuple CIC-IDS2017 (71-feature) flow extractor and scorer for Wireshark PCAP/PCAPNG."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scapy.all import ICMP, IP, TCP, UDP, IPv6, PcapReader

from src.data.preprocess import apply_signed_log1p
from src.models.autoencoders import build_neural_model
from src.models.stacker import _apply_zscore, _build_fused_representation

NEURAL_MODELS = ("res_ae", "dae", "mlp_ae", "vae")
IDLE_THRESHOLD_SEC = 5.0


def _stats(vals: list[float]) -> tuple[float, float, float, float]:
    """Return (min, max, mean, std) safely for empty/singleton lists."""
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.min()), float(arr.max()), float(arr.mean()), float(arr.std())


def _active_idle_stats(times: list[float]) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    if len(times) < 2:
        return (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    actives: list[float] = []
    idles: list[float] = []
    burst_start = times[0]
    prev = times[0]
    for t in times[1:]:
        gap = t - prev
        if gap >= IDLE_THRESHOLD_SEC:
            actives.append(max(prev - burst_start, 0.0) * 1e6)
            idles.append(gap * 1e6)
            burst_start = t
        prev = t
    if idles:
        actives.append(max(prev - burst_start, 0.0) * 1e6)
    return _stats(actives), _stats(idles)


def extract_cicids_flows_from_pcap(
    pcap_path: Path | str,
    feature_names: list[str],
    max_packets: int | None = 50_000,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Aggregate Wireshark packets into bidirectional CIC-IDS2017 flows (71 encoded features)."""
    start = time.perf_counter()
    flows: dict[tuple[str, str, int, int, int], dict[str, Any]] = {}
    proto_counts: Counter[str] = Counter()
    total_packets = 0

    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            total_packets += 1
            ts = float(pkt.time)
            pkt_len = float(len(pkt))

            if pkt.haslayer(IP):
                ip = pkt[IP]
                src_ip, dst_ip = str(ip.src), str(ip.dst)
                proto = int(ip.proto)
                ip_hdr = float((ip.ihl or 5) * 4)
            elif pkt.haslayer(IPv6):
                ip6 = pkt[IPv6]
                src_ip, dst_ip = str(ip6.src), str(ip6.dst)
                proto = int(ip6.nh)
                ip_hdr = 40.0
            else:
                proto_counts["OTHER"] += 1
                if max_packets is not None and total_packets >= max_packets:
                    break
                continue

            sport = dport = 0
            hdr_len = ip_hdr
            payload_len = 0.0
            win_bytes = 0.0
            fin = syn = rst = psh = ack = urg = cwe = ece = 0
            main_proto = "OTHER"

            if pkt.haslayer(TCP):
                tcp = pkt[TCP]
                sport, dport = int(tcp.sport), int(tcp.dport)
                tcp_hdr = float((tcp.dataofs or 5) * 4)
                hdr_len += tcp_hdr
                payload_len = max(float(len(tcp.payload)), 0.0)
                win_bytes = float(tcp.window or 0)
                flags = int(tcp.flags)
                fin = 1 if flags & 0x01 else 0
                syn = 1 if flags & 0x02 else 0
                rst = 1 if flags & 0x04 else 0
                psh = 1 if flags & 0x08 else 0
                ack = 1 if flags & 0x10 else 0
                urg = 1 if flags & 0x20 else 0
                ece = 1 if flags & 0x40 else 0
                cwe = 1 if flags & 0x80 else 0
                main_proto = "HTTPS" if 443 in (sport, dport) else ("HTTP" if 80 in (sport, dport) else "TCP")
            elif pkt.haslayer(UDP):
                udp = pkt[UDP]
                sport, dport = int(udp.sport), int(udp.dport)
                hdr_len += 8.0
                payload_len = max(float(len(udp.payload)), 0.0)
                main_proto = "DNS" if 53 in (sport, dport) else ("HTTPS" if 443 in (sport, dport) else "UDP")
            elif pkt.haslayer(ICMP):
                main_proto = "ICMP"

            proto_counts[main_proto] += 1

            # Canonical bidirectional key; first packet establishes fwd direction
            a = (src_ip, sport)
            b = (dst_ip, dport)
            if a <= b:
                key = (a[0], b[0], a[1], b[1], proto)
            else:
                key = (b[0], a[0], b[1], a[1], proto)

            if key not in flows:
                flows[key] = {
                    "fwd_ep": a,
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "proto": proto,
                    "main_proto": main_proto,
                    "all_times": [],
                    "all_lens": [],
                    "fwd_times": [],
                    "bwd_times": [],
                    "fwd_lens": [],
                    "bwd_lens": [],
                    "fwd_hdr": 0.0,
                    "bwd_hdr": 0.0,
                    "fwd_psh": 0,
                    "fwd_urg": 0,
                    "fwd_act": 0,
                    "fwd_seg_min": float("inf"),
                    "init_fwd_win": -1.0,
                    "init_bwd_win": -1.0,
                    "flags": defaultdict(int),
                    "icmp_cnt": 0,
                }

            fl = flows[key]
            fl["all_times"].append(ts)
            fl["all_lens"].append(pkt_len)
            if main_proto == "ICMP":
                fl["icmp_cnt"] += 1
            fl["flags"]["fin"] += fin
            fl["flags"]["syn"] += syn
            fl["flags"]["rst"] += rst
            fl["flags"]["psh"] += psh
            fl["flags"]["ack"] += ack
            fl["flags"]["urg"] += urg
            fl["flags"]["cwe"] += cwe
            fl["flags"]["ece"] += ece

            if a == fl["fwd_ep"]:
                fl["fwd_times"].append(ts)
                fl["fwd_lens"].append(pkt_len)
                fl["fwd_hdr"] += hdr_len
                fl["fwd_psh"] += psh
                fl["fwd_urg"] += urg
                if payload_len > 0:
                    fl["fwd_act"] += 1
                fl["fwd_seg_min"] = min(fl["fwd_seg_min"], hdr_len)
                if fl["init_fwd_win"] < 0 and pkt.haslayer(TCP):
                    fl["init_fwd_win"] = win_bytes
            else:
                fl["bwd_times"].append(ts)
                fl["bwd_lens"].append(pkt_len)
                fl["bwd_hdr"] += hdr_len
                if fl["init_bwd_win"] < 0 and pkt.haslayer(TCP):
                    fl["init_bwd_win"] = win_bytes

            if max_packets is not None and total_packets >= max_packets:
                break

    feat_rows: list[list[float]] = []
    meta_rows: list[dict[str, Any]] = []

    for idx, fl in enumerate(flows.values()):
        all_t = sorted(fl["all_times"])
        if len(all_t) < 2:
            continue
        dur_sec = max(all_t[-1] - all_t[0], 1e-6)
        dur_us = dur_sec * 1e6

        fwd_t = sorted(fl["fwd_times"])
        bwd_t = sorted(fl["bwd_times"])
        fwd_l = fl["fwd_lens"]
        bwd_l = fl["bwd_lens"]
        all_l = fl["all_lens"]

        n_fwd = len(fwd_l)
        n_bwd = len(bwd_l)
        n_all = len(all_l)
        fwd_bytes = float(sum(fwd_l))
        bwd_bytes = float(sum(bwd_l))

        f_min, f_max, f_mean, f_std = _stats(fwd_l)
        b_min, b_max, b_mean, b_std = _stats(bwd_l)
        a_min, a_max, a_mean, a_std = _stats(all_l)

        all_iats = (np.diff(all_t) * 1e6).tolist()
        fwd_iats = (np.diff(fwd_t) * 1e6).tolist() if n_fwd > 1 else []
        bwd_iats = (np.diff(bwd_t) * 1e6).tolist() if n_bwd > 1 else []
        fi_min, fi_max, fi_mean, fi_std = _stats(all_iats)
        fw_min, fw_max, fw_mean, fw_std = _stats(fwd_iats)
        bw_min, bw_max, bw_mean, bw_std = _stats(bwd_iats)

        (act_mean, act_std, act_max, act_min) = (0.0, 0.0, 0.0, 0.0)
        act_stats, idle_stats = _active_idle_stats(all_t)
        act_min, act_max, act_mean, act_std = act_stats
        idl_min, idl_max, idl_mean, idl_std = idle_stats

        proto = fl["proto"]
        fmap = {
            "Flow Duration": dur_us,
            "Total Fwd Packets": float(n_fwd),
            "Total Backward Packets": float(n_bwd),
            "Fwd Packets Length Total": fwd_bytes,
            "Bwd Packets Length Total": bwd_bytes,
            "Fwd Packet Length Max": f_max,
            "Fwd Packet Length Min": f_min,
            "Fwd Packet Length Mean": f_mean,
            "Fwd Packet Length Std": f_std,
            "Bwd Packet Length Max": b_max,
            "Bwd Packet Length Min": b_min,
            "Bwd Packet Length Mean": b_mean,
            "Bwd Packet Length Std": b_std,
            "Flow Bytes/s": (fwd_bytes + bwd_bytes) / dur_sec,
            "Flow Packets/s": n_all / dur_sec,
            "Flow IAT Mean": fi_mean,
            "Flow IAT Std": fi_std,
            "Flow IAT Max": fi_max,
            "Flow IAT Min": fi_min,
            "Fwd IAT Total": float(sum(fwd_iats)),
            "Fwd IAT Mean": fw_mean,
            "Fwd IAT Std": fw_std,
            "Fwd IAT Max": fw_max,
            "Fwd IAT Min": fw_min,
            "Bwd IAT Total": float(sum(bwd_iats)),
            "Bwd IAT Mean": bw_mean,
            "Bwd IAT Std": bw_std,
            "Bwd IAT Max": bw_max,
            "Bwd IAT Min": bw_min,
            "Fwd PSH Flags": float(fl["fwd_psh"]),
            "Fwd URG Flags": float(fl["fwd_urg"]),
            "Fwd Header Length": float(fl["fwd_hdr"]),
            "Bwd Header Length": float(fl["bwd_hdr"]),
            "Fwd Packets/s": n_fwd / dur_sec,
            "Bwd Packets/s": n_bwd / dur_sec,
            "Packet Length Min": a_min,
            "Packet Length Max": a_max,
            "Packet Length Mean": a_mean,
            "Packet Length Std": a_std,
            "Packet Length Variance": a_std ** 2,
            "FIN Flag Count": float(fl["flags"]["fin"]),
            "SYN Flag Count": float(fl["flags"]["syn"]),
            "RST Flag Count": float(fl["flags"]["rst"]),
            "PSH Flag Count": float(fl["flags"]["psh"]),
            "ACK Flag Count": float(fl["flags"]["ack"]),
            "URG Flag Count": float(fl["flags"]["urg"]),
            "CWE Flag Count": float(fl["flags"]["cwe"]),
            "ECE Flag Count": float(fl["flags"]["ece"]),
            "Down/Up Ratio": float(n_bwd / max(n_fwd, 1)),
            "Avg Packet Size": a_mean,
            "Avg Fwd Segment Size": f_mean,
            "Avg Bwd Segment Size": b_mean,
            "Subflow Fwd Packets": float(n_fwd),
            "Subflow Fwd Bytes": fwd_bytes,
            "Subflow Bwd Packets": float(n_bwd),
            "Subflow Bwd Bytes": bwd_bytes,
            "Init Fwd Win Bytes": float(max(fl["init_fwd_win"], 0.0)),
            "Init Bwd Win Bytes": float(max(fl["init_bwd_win"], 0.0)),
            "Fwd Act Data Packets": float(fl["fwd_act"]),
            "Fwd Seg Size Min": float(fl["fwd_seg_min"] if fl["fwd_seg_min"] < float("inf") else 0.0),
            "Active Mean": act_mean,
            "Active Std": act_std,
            "Active Max": act_max,
            "Active Min": act_min,
            "Idle Mean": idl_mean,
            "Idle Std": idl_std,
            "Idle Max": idl_max,
            "Idle Min": idl_min,
            "Protocol_0": 1.0 if proto == 0 else 0.0,
            "Protocol_6": 1.0 if proto == 6 else 0.0,
            "Protocol_17": 1.0 if proto == 17 else 0.0,
        }
        feat_rows.append([fmap.get(c, 0.0) for c in feature_names])
        meta_rows.append(
            {
                "Window": idx,
                "Time_Sec": round(all_t[0], 3),
                "Top_Flow": f"{fl['src_ip']} → {fl['dst_ip']}",
                "Protocol": fl["main_proto"],
                "Packets": n_all,
                "ICMP_Packets": int(fl["icmp_cnt"]),
                "Avg_Pkt_Bytes": round(a_mean, 1),
                "Rate_pps": round(n_all / dur_sec, 1),
            }
        )

    X_raw = np.array(feat_rows, dtype=np.float32) if feat_rows else np.empty((0, len(feature_names)), dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)
    if not meta_df.empty:
        t0 = float(meta_df["Time_Sec"].min())
        meta_df["Elapsed_Sec"] = (meta_df["Time_Sec"] - t0).round(2)

    info = {
        "total_packets_parsed": total_packets,
        "total_windows": len(feat_rows),
        "window_size": "bidirectional_flow",
        "parse_time_sec": round(time.perf_counter() - start, 2),
        "protocol_counts": dict(proto_counts),
    }
    return X_raw, meta_df, info


def load_cicids_inference_bundle(repo_root: Path | str = Path("."), seed: int = 42) -> dict[str, Any] | None:
    """Load CIC-IDS2017 in_domain scaler, Stage-1 weights, and optional final stack bundle."""
    root = Path(repo_root)
    proc_dir = root / "data" / "processed" / "in_domain"
    art_dir = root / "artifacts" / "stage1" / "in_domain"
    res_dir = root / "results"
    if not (proc_dir / "features.json").exists() or not (art_dir / f"res_ae_seed{seed}.pt").exists():
        return None

    features = json.loads((proc_dir / "features.json").read_text(encoding="utf-8"))
    scaler_obj = joblib.load(proc_dir / "scaler.joblib")
    scaler = scaler_obj["scaler"] if isinstance(scaler_obj, dict) else scaler_obj

    models: dict[str, Any] = {}
    for nm in NEURAL_MODELS:
        ckpt = art_dir / f"{nm}_seed{seed}.pt"
        if ckpt.exists():
            mdl = build_neural_model(nm, input_dim=len(features), latent_dim=16)
            mdl.load_state_dict(torch.load(ckpt, map_location="cpu"))
            mdl.eval()
            models[nm] = mdl

    s1_thresholds: dict[str, Any] = {}
    s1_path = res_dir / f"in_domain_stage1_seed{seed}.json"
    if s1_path.exists():
        s1_metrics = json.loads(s1_path.read_text(encoding="utf-8"))
        s1_thresholds = {k: v["metrics"]["thresholds"] for k, v in s1_metrics.get("models", {}).items()}

    final_bundle = None
    final_path = root / "artifacts" / "final" / "in_domain" / f"final_stack_bundle_seed{seed}.joblib"
    if final_path.exists():
        final_bundle = joblib.load(final_path)

    return {
        "features": features,
        "scaler": scaler,
        "models": models,
        "s1_thresholds": s1_thresholds,
        "final_bundle": final_bundle,
    }


def score_cicids_pcap(
    pcap_path: Path | str,
    bundle: dict[str, Any],
    model_name: str = "final_stacked_nids",
    percentile: str = "p95",
    max_packets: int | None = 50_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    X_raw, meta_df, parse_info = extract_cicids_flows_from_pcap(pcap_path, bundle["features"], max_packets=max_packets)
    if len(X_raw) == 0:
        return meta_df, {**parse_info, "anomaly_count": 0, "anomaly_rate_pct": 0.0, "threshold": 0.0}

    # Separate 68 numeric + 3 one-hot Protocol columns
    X_num = apply_signed_log1p(X_raw[:, :-3])
    X_cat = X_raw[:, -3:]
    X_scaled = np.hstack([np.clip(bundle["scaler"].transform(X_num), -10.0, 10.0), X_cat]).astype(np.float32)

    t0 = time.perf_counter()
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
            "rank_mean": Z_x.mean(axis=1).astype(np.float32),
            "latent_iforest": -fb["latent_iso"].decision_function(F_x).astype(np.float32),
            "latent_mahalanobis": mahal,
        }
        s2_zp = fb["s2_z_params"]
        scores = np.column_stack(
            [np.clip((s2_scores[nm] - s2_zp[nm][0]) / s2_zp[nm][1], -50.0, 50.0) for nm in fb["final_components"]]
        ).mean(axis=1).astype(np.float32)
        threshold = float(fb["final_thresholds"].get(percentile, 2.0))
    else:
        mdl = bundle["models"][model_name]
        scores, _, _ = mdl.predict_scores_and_latents(X_scaled, device="cpu")
        threshold = float(bundle["s1_thresholds"].get(model_name, {}).get(percentile, {}).get("threshold", np.percentile(scores, 95)))

    infer_ms = (time.perf_counter() - t0) * 1000.0
    is_anomaly = scores > threshold
    res = meta_df.copy()
    res["Anomaly_Score"] = np.round(scores, 4)
    res["Threshold"] = round(threshold, 4)
    res["Verdict"] = np.where(is_anomaly, "ANOMALY", "NORMAL")

    return res, {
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
        "icmp_windows": int((res["ICMP_Packets"] > 0).sum()),
        "icmp_flagged": int(((res["ICMP_Packets"] > 0) & is_anomaly).sum()),
    }
