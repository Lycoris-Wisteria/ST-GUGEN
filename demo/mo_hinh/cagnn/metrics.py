"""Độ đo cho next-POI với đúng 1 POI đích mỗi mẫu.

rank = 1 + số POI có điểm CAO HƠN điểm của POI đích (ties không bị phạt).
  ACC@K (= HR@K = Recall@K) : tỉ lệ mẫu có rank <= K
  NDCG@K                    : 1/log2(rank+1) nếu rank <= K, ngược lại 0
  MAP@K (mặc định "group") : công thức kịch bản thực nghiệm của nhóm: AP@K = (1/K)·Σ_i P(i)·rel(i).
                              Với 1 POI đích: = 1/(K·rank) nếu rank <= K, ngược lại 0.
  MAP@K ("standard")        : AP chuẩn = 1/rank nếu rank <= K (lớn hơn công thức nhóm đúng K lần)
  MRR                       : trung bình 1/rank, không giới hạn K

LƯU Ý: mặc định dùng công thức MAP của nhóm để cùng thước đo với các baseline. Đổi sang AP chuẩn bằng
map_formula="standard" (train.py: --map_formula standard).
"""
from __future__ import annotations

import numpy as np
import torch


def ranks_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    tgt = logits.gather(1, target.unsqueeze(1))
    return (logits > tgt).sum(1) + 1


def summarize(ranks: np.ndarray, ks=(1, 5, 10, 20), map_formula: str = "group") -> dict:
    if map_formula not in ("group", "standard"):
        raise ValueError("map_formula phải là 'group' hoặc 'standard'")
    r = np.asarray(ranks, dtype="float64")
    out = {"n": int(len(r)), "MRR": float(np.mean(1.0 / r))}
    for k in ks:
        hit = r <= k
        out[f"ACC@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float(np.mean(np.where(hit, 1.0 / np.log2(r + 1), 0.0)))
        ap = np.where(hit, 1.0 / r, 0.0)
        out[f"MAP@{k}"] = float(np.mean(ap / k if map_formula == "group" else ap))
    return out
