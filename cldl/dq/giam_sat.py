"""Giám sát: lưu lịch sử đo, so với lần đo trước, cổng chất lượng."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .do_luong import (ASPECT_COLOR, ASPECTS, BAD, GOOD, GRID, INK, MUTED, PLOT_RC, VERSION, WARN, _clean, as_datetime, md, plt, show_fig,
                       table_columns, vn)


HISTORY_COLS = ["run_id", "run_at", "snapshot", "code_version", "config_sha256", "table", "kind", "item", "aspect",
                "level", "model_inputs", "n_units", "n_violations", "n_exposed", "value", "grade", "detail"]

def profile_table(cfg: dict, table: str, df: pd.DataFrame) -> dict:
    """Định danh của bảng để so giữa các lần đo: số dòng, danh sách cột, mốc thời gian mới nhất."""
    fmt = cfg["reference"].get("datetime_format")
    latest = {}
    for c in cfg["tables"][table].get("time_columns", []):
        if c in df.columns:
            mx = as_datetime(df[c], fmt).max()
            latest[c] = None if pd.isna(mx) else str(mx)
    return {"n_rows": len(df), "columns": sorted(table_columns(cfg, table)), "latest": latest}

def history_rows(frames: dict, meta: dict, profiles: dict) -> pd.DataFrame:
    base = {"run_id": meta["run_id"], "run_at": meta["run_at"], "snapshot": meta["T_ref"],
            "code_version": meta["version"], "config_sha256": meta["config_sha256"]}
    rows = []
    for r in frames["rules"].itertuples():
        rows.append({**base, "table": r.table, "kind": "rule", "item": r.rule_id, "aspect": r.aspect, "level": r.level,
                     "model_inputs": r.model_inputs, "n_units": r.n_units, "n_violations": r.n_violations,
                     "n_exposed": r.n_exposed, "value": r.score, "grade": r.grade})
    for a in frames["aspects"].itertuples():
        if a.status == "Đo được":
            rows.append({**base, "table": a.table, "kind": "aspect", "item": a.aspect, "aspect": a.aspect,
                         "n_units": a.n_units, "n_violations": a.n_violations, "value": a.score, "grade": a.grade})
    for t, p in profiles.items():
        rows.append({**base, "table": t, "kind": "volume", "item": "n_rows", "value": p["n_rows"]})
        rows.append({**base, "table": t, "kind": "schema", "item": "columns", "value": len(p["columns"]),
                     "detail": ";".join(p["columns"])})
        for c, v in p["latest"].items():
            rows.append({**base, "table": t, "kind": "freshness", "item": c, "detail": v})
    return pd.DataFrame(rows).reindex(columns=HISTORY_COLS)

def read_history(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLS)
    return pd.read_csv(path, dtype={"detail": "string", "model_inputs": "string"}, keep_default_na=False, na_values=[""])

def compare_runs(cfg: dict, cur: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """Cảnh báo của lần đo hiện tại so với lần trước (prev rỗng = lần đầu). Mỗi dòng: OK / WARNING / CRITICAL kèm lý do."""
    mon = cfg.get("monitoring") or {}
    max_drop = float(mon.get("max_drop", 0.001))
    order = {GOOD: 0, WARN: 1, BAD: 2}
    p = prev.set_index(["table", "kind", "item"]) if len(prev) else None
    out = []
    for r in cur.itertuples():
        key = (r.table, r.kind, r.item)
        old = p.loc[key] if (p is not None and key in p.index) else None
        if isinstance(old, pd.DataFrame):
            old = old.iloc[-1]
        reasons, alert = [], "OK"
        prev_v = None if old is None else (old["detail"] if r.kind == "freshness" else old["value"])
        if r.kind == "rule" and r.grade == "BỎ QUA":
            alert = "WARNING"
            reasons.append("quy tắc bị bỏ qua (thiếu cột/bảng): không còn đo được")
        elif r.kind in ("rule", "aspect"):
            if r.kind == "rule" and (r.level == "report" or r.grade not in order):
                continue
            if r.grade == BAD:
                alert = "CRITICAL"
                reasons.append("mức Tệ")
            elif r.grade == WARN:
                alert = "WARNING"
                reasons.append("mức Chú ý")
            if old is not None and pd.notna(prev_v) and pd.notna(r.value):
                if float(prev_v) - float(r.value) > max_drop:
                    reasons.append(f"điểm giảm {float(prev_v) - float(r.value):.6f}")
                if order.get(r.grade, 0) > order.get(old["grade"], 0):
                    reasons.append(f"xếp hạng xấu đi ({old['grade']} → {r.grade})")
                if alert == "OK" and len(reasons):
                    alert = "WARNING"
        elif r.kind == "volume" and old is not None and pd.notna(prev_v) and float(prev_v) > 0:
            ratio = float(r.value) / float(prev_v)
            if ratio < float(mon.get("volume_min_ratio", 0.99)) or ratio > float(mon.get("volume_max_ratio", 2.0)):
                alert = "WARNING"
                reasons.append(f"số dòng thay đổi bất thường ({int(prev_v):,} → {int(r.value):,})")
        elif r.kind == "schema" and old is not None:
            a, b = set(str(old["detail"] or "").split(";")) - {""}, set(str(r.detail or "").split(";")) - {""}
            if a != b:
                alert = "WARNING"
                reasons.append("; ".join(x for x in (f"mất cột {sorted(a - b)}" if a - b else "",
                                                       f"thêm cột {sorted(b - a)}" if b - a else "") if x))
        elif r.kind == "freshness" and old is not None and pd.notna(old["detail"]) and pd.notna(r.detail):
            if str(r.detail) < str(old["detail"]):
                alert = "WARNING"
                reasons.append(f"mốc mới nhất lùi lại ({old['detail']} → {r.detail})")
        out.append({"table": r.table, "kind": r.kind, "item": r.item, "aspect": r.aspect, "level": r.level,
                    "model_inputs": r.model_inputs if isinstance(r.model_inputs, str) else "", "n_exposed": r.n_exposed, "prev": prev_v, "now": r.value if r.kind != "freshness" else r.detail,
                    "is_new": old is None, "alert": alert, "reason": "; ".join(reasons)})
    return pd.DataFrame(out)

def quality_gate(alerts: pd.DataFrame) -> tuple[bool, list[str]]:
    """KHÔNG ĐẠT khi có quy tắc CRITICAL làm hỏng bản ghi của mô hình (độ phơi nhiễm > 0; nếu không tính được độ phơi nhiễm
    thì xét quy tắc có liên quan tới cột đầu vào của mô hình không). Lỗi ở cột mô hình không dùng chỉ cảnh báo, không chặn."""
    if not len(alerts):
        return True, []
    crit = alerts[(alerts["kind"] == "rule") & (alerts["alert"] == "CRITICAL")]
    exp = pd.to_numeric(crit["n_exposed"], errors="coerce")
    bad = crit[(exp > 0) | (exp.isna() & crit["model_inputs"].fillna("").ne(""))]
    return len(bad) == 0, [f"{r.table}.{r.item} ({r.model_inputs}"
                           + ("" if pd.isna(pd.to_numeric(r.n_exposed, errors="coerce")) else f", {int(float(r.n_exposed)):,} bản ghi") + ")"
                           for r in bad.itertuples()]

def so_sanh(cfg: dict, fr: dict, kq: dict, out_dir: str | Path = ".") -> dict:
    """So lần đo này với lần gần nhất trong file lịch sử (chưa ghi gì)."""
    hist_path = Path(out_dir) / cfg["run"].get("history", "lich_su_cldl.csv")
    ref, run = cfg["reference"], cfg["_run"]
    meta = {**run, "T_ref": ref["T_ref"], "T_start": ref["T_start"], "version": VERSION, "config_sha256": cfg["_sha256"],
            "rows": {t: tr.n_rows for t, tr in kq.items()}}
    cur = history_rows(fr, meta, {t: tr.profile for t, tr in kq.items()})
    hist = read_history(hist_path)
    hist = hist[hist["run_id"] != run["run_id"]]
    prev_id = hist["run_id"].iloc[-1] if len(hist) else None
    prev = hist[hist["run_id"] == prev_id] if prev_id else hist
    alerts = compare_runs(cfg, cur, prev)
    passed, reasons = quality_gate(alerts)
    meta.update(prev_run=prev_id, config_changed=bool(prev_id) and prev["config_sha256"].iloc[0] != cfg["_sha256"],
                gate={"passed": passed, "reasons": reasons})
    return {"meta": meta, "alerts": alerts, "cur": cur, "path": hist_path}

def luu_lich_su(ls: dict):
    """Ghi thêm lần đo vào file lịch sử; chạy lại ô này trong cùng lần đo thì không ghi trùng."""
    p, cur = ls["path"], ls["cur"]
    if len(read_history(p).query("run_id == @cur.run_id.iloc[0]")):
        print(f"Lần đo {cur.run_id.iloc[0]} đã có trong {p}, không ghi lại.")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    cur.to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8")
    print(f"Đã ghi {len(cur)} dòng vào {p.resolve()}")

LAB = {"rule": "quy tắc", "aspect": "khía cạnh", "volume": "số dòng", "schema": "lược đồ", "freshness": "mốc mới nhất"}

def _fmt(x, kind):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "-"
    if kind in ("rule", "aspect"):
        return vn(float(x))
    return f"{int(float(x)):,}" if kind in ("volume", "schema") else str(x)

def hien_so_sanh(ls: dict):
    m, al = ls["meta"], ls["alerts"]
    md(["| Thông tin | Giá trị |", "|---|---|",
        f"| Mã lần đo | {m['run_id']} |", f"| Snapshot (T_ref) / T_start | {m['T_ref']} / {m['T_start']} |",
        f"| Phiên bản code / mã băm quy tắc | {m['version']} / {m['config_sha256'][:12]} |",
        f"| So với lần đo | {m['prev_run'] or 'không có (lần đo đầu tiên)'} |"])
    if m["config_changed"]:
        md(["⚠ Quy tắc khác lần đo trước: chênh lệch có thể do đổi quy tắc, không phải do dữ liệu."])
    cnt = al["alert"].value_counts()
    a = al[al["alert"] != "OK"].assign(_o=lambda d: d["alert"].map({"CRITICAL": 0, "WARNING": 1})).sort_values(["_o", "table", "kind"])
    L = [f"CRITICAL: {cnt.get('CRITICAL', 0)} - WARNING: {cnt.get('WARNING', 0)} - OK: {cnt.get('OK', 0)}", "",
         "| Mức | Bảng | Loại | Mục | Đầu vào mô hình | Lần trước | Lần này | Lý do |", "|---|---|---|---|---|---:|---:|---|"]
    L += [f"| {r.alert} | {r.table} | {LAB[r.kind]} | {r.item} | {r.model_inputs or '-'} | {_fmt(r.prev, r.kind)} | "
          f"{_fmt(r.now, r.kind)} | {r.reason} |" for r in a.itertuples()]
    md(L)
    p = al[al["kind"].isin(["volume", "schema", "freshness"])]
    md(["", "| Bảng | Loại | Mục | Lần trước | Lần này |", "|---|---|---|---:|---:|"]
       + [f"| {r.table} | {LAB[r.kind]} | {r.item} | {_fmt(r.prev, r.kind)} | {_fmt(r.now, r.kind)} |" for r in p.itertuples()])
    plot_trend(ls)


def plot_trend(ls: dict):
    """Điểm khía cạnh của từng bảng qua các lần đo (lịch sử + lần này); cần ít nhất 2 lần đo."""
    h = pd.concat([read_history(ls["path"]).query("run_id != @ls['meta']['run_id']"), ls["cur"]], ignore_index=True)
    h = h[h["kind"] == "aspect"]
    runs = list(dict.fromkeys(h["run_id"]))
    if len(runs) < 2:
        md(["", "*Biểu đồ xu hướng cần ít nhất 2 lần đo trong lịch sử.*"])
        return
    tick = {r: f"{g['snapshot'].iloc[0]}\n{str(g['run_at'].iloc[0])[:10]}" for r, g in h.groupby("run_id")}
    tables = list(dict.fromkeys(h["table"]))
    x = {r: i for i, r in enumerate(runs)}
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, len(tables), figsize=(3.2 * len(tables), 3.6), sharey=True, squeeze=False)
        for ax, t in zip(axes[0], tables):
            for a in ASPECTS:
                d = h[(h["table"] == t) & (h["aspect"] == a)]
                if len(d):
                    ax.plot(d["run_id"].map(x), d["value"].astype(float), marker="o", ms=5, lw=2, color=ASPECT_COLOR[a], label=a)
            ax.set_title(t, loc="left", color=INK, fontsize=11, fontweight="bold")
            ax.set_xticks(range(len(runs)), [tick[r] for r in runs], fontsize=7.5)
            ax.grid(axis="y", color=GRID)
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:.2f}".replace(".", ","))
            _clean(ax, keep=("bottom", "left"))
        axes[0][0].set_ylabel("Điểm khía cạnh", color=MUTED, fontsize=9)
        hs, ls_ = [], []
        for ax in axes[0]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in ls_:
                    hs.append(hh)
                    ls_.append(ll)
        fig.legend(hs, ls_, loc="lower center", ncol=len(ls_), frameon=False, fontsize=9, labelcolor=MUTED)
        fig.suptitle("Điểm khía cạnh qua các lần đo (snapshot / ngày đo)", x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        show_fig(fig)

def hien_cong(ls: dict, strict: bool = False):
    g = ls["meta"]["gate"]
    md([f"**Cổng chất lượng: {'ĐẠT' if g['passed'] else 'KHÔNG ĐẠT'}**"]
       + ([f"- {x}" for x in g["reasons"]] if g["reasons"] else ["Không có quy tắc mức Tệ nào làm hỏng bản ghi của mô hình."]))
    if strict and not g["passed"]:
        raise RuntimeError("Cổng chất lượng KHÔNG ĐẠT: " + "; ".join(g["reasons"]))
