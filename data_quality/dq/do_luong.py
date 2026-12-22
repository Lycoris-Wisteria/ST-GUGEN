"""Đo: đọc dữ liệu, dựng tham chiếu liên bảng, chạy quy tắc, tính điểm, độ phơi nhiễm; các hàm hiển thị cho notebook."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from IPython.display import HTML, Image, Markdown, display

from .kiem_tra import SPECS, RuleCtx, RuleOut, as_datetime, short, to_num

VERSION = "6.0.0"
CONFIG_PATH = Path(__file__).with_name("quy_tac.yaml")
INK, MUTED = "#1e293b", "#64748b"
GRID, LINE, NEUTRAL = "#e9edf2", "#cbd5e1", "#a3adbb"

ASPECTS = ["Đầy đủ", "Duy nhất", "Nhất quán", "Kịp thời", "Hợp lệ", "Chính xác"]

GOOD, WARN, BAD, REPORT, NOTE = "Tốt", "Chú ý", "Tệ", "Chỉ báo cáo", "N/A"

ACTION = {GOOD: "Dùng trực tiếp", WARN: "Ghi nhận, gắn cờ hoặc xử lý nhẹ", BAD: "Phải sửa / điền / loại trước khi dùng"}

def table_path(cfg: dict, table: str) -> Path:
    return Path(cfg["run"]["data_dir"]) / cfg["tables"][table]["file"]

def table_columns(cfg: dict, table: str) -> list[str]:
    return pq.ParquetFile(table_path(cfg, table)).schema_arrow.names

def read_columns(cfg: dict, table: str, columns: list[str]) -> pd.DataFrame:
    cols = [c for c in columns if c in table_columns(cfg, table)]
    return pd.read_parquet(table_path(cfg, table), columns=cols)

def heavy_present(cfg: dict, table: str, col: str, allow_empty: bool = False) -> np.ndarray:
    """Mảng True/False cho biết từng dòng của một cột dung lượng lớn (vd. review.text) có giá trị hay không; đọc từng phần (batch) để không tốn RAM."""
    out = []
    for batch in pq.ParquetFile(table_path(cfg, table)).iter_batches(columns=[col], batch_size=200_000):
        arr = batch.column(0)
        ok = pc.is_valid(arr)
        if not allow_empty and (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            nonblank = pc.invert(pc.equal(pc.utf8_trim_whitespace(arr), ""))
            ok = pc.and_(ok, pc.fill_null(nonblank, False))
        out.append(ok.to_numpy(zero_copy_only=False).astype(bool))
    return np.concatenate(out) if out else np.zeros(0, dtype=bool)

def load_table(cfg: dict, table: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Trả về (DataFrame các cột thường, {cột dung lượng lớn: mảng True/False 'có giá trị'})."""
    tc = cfg["tables"][table]
    heavy = list(tc.get("heavy_columns", []))
    all_cols = table_columns(cfg, table)
    df = pd.read_parquet(table_path(cfg, table), columns=[c for c in all_cols if c not in heavy])
    hp = {}
    for c in heavy:
        if c in all_cols:
            allow = bool(tc.get("columns", {}).get(c, {}).get("allow_empty", False))
            hp[c] = heavy_present(cfg, table, c, allow)
            if len(hp[c]) != len(df):
                raise ValueError(f"{table}.{c}: số dòng của cột dung lượng lớn {len(hp[c])} != {len(df)}")
    return df, hp

@dataclass
class Context:
    key_index: dict = field(default_factory=dict)
    series: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    n_records: int = 0
    rec_codes: dict = field(default_factory=dict)
    exposed: dict = field(default_factory=dict)

    def index(self, name: str) -> pd.Index:
        if name not in self.key_index:
            raise KeyError(f"chưa có tham chiếu khóa '{name}' (bảng nguồn không có file)")
        return self.key_index[name]

    def get(self, name: str) -> pd.Series:
        if name not in self.series:
            raise KeyError(f"chưa có tham chiếu '{name}'")
        return self.series[name]

def _unique_index(s: pd.Series) -> pd.Index:
    return pd.Index(s.dropna().unique())

def _needs(cfg: dict, rule_type: str) -> bool:
    return any(r.get("type") == rule_type for tc in cfg["tables"].values() for r in tc.get("rules", []))

def build_context(cfg: dict) -> Context:
    ctx = Context()
    ref = cfg["reference"]
    fmt = ref.get("datetime_format")
    t_end = pd.Timestamp(ref["T_ref"]) + pd.Timedelta(days=1)
    tcfg, ex = cfg["tables"], cfg.get("_exists", {})

    if "business" in tcfg and ex.get("business", True):
        b = read_columns(cfg, "business", ["business_id"])
        ctx.key_index["business.business_id"] = _unique_index(b["business_id"])
        ctx.notes.append(f"business: {len(ctx.key_index['business.business_id']):,} business_id duy nhất")

    if "user" in tcfg and ex.get("user", True):
        u = read_columns(cfg, "user", ["user_id", "yelping_since"])
        ctx.key_index["user.user_id"] = _unique_index(u["user_id"])
        ys = pd.Series(as_datetime(u["yelping_since"], fmt).to_numpy(), index=u["user_id"].to_numpy())
        ctx.series["user.yelping_since"] = ys[~ys.index.duplicated(keep="first")]
        ctx.notes.append(f"user: {len(ctx.key_index['user.user_id']):,} user_id duy nhất")

    r = None
    if "review" in tcfg and ex.get("review", True):
        r = read_columns(cfg, "review", ["business_id", "user_id", "stars"] + tcfg["review"].get("time_columns", []))
        r["stars"] = to_num(r["stars"])
        for key in ("business_id", "user_id"):
            g = r.groupby(key)["stars"]
            ctx.series[f"review_n_by_{key[:-3]}"] = g.size()
            ctx.series[f"review_mean_by_{key[:-3]}"] = g.mean()
        ctx.notes.append(f"review: {len(r):,} dòng làm tham chiếu (số review, trung bình sao)")

    m = cfg.get("model") or {}
    rt = m.get("records")
    if rt in tcfg and ex.get(rt, True):
        keys = [k for k in dict.fromkeys((m.get("links") or {}).values()) if k in table_columns(cfg, rt)]
        d = r if (rt == "review" and r is not None and all(k in r.columns for k in keys)) else read_columns(cfg, rt, keys)
        ctx.n_records = len(d) if keys else pq.ParquetFile(table_path(cfg, rt)).metadata.num_rows
        for k in keys:
            cat = pd.Categorical(d[k])
            ctx.rec_codes[k] = (pd.Index(cat.categories), np.asarray(cat.codes, dtype=np.int32))
        ctx.exposed = {inp: np.zeros(ctx.n_records, dtype=bool) for inp in m.get("inputs", {})}
        ctx.notes.append(f"mô hình: {ctx.n_records:,} bản ghi check-in từ bảng {rt}")

    if _needs(cfg, "activity_rate"):
        parts = []
        for t in ("review", "tip", "checkin"):
            if t in tcfg and ex.get(t, True):
                tc = tcfg[t].get("time_columns", [])
                if not tc or "business_id" not in table_columns(cfg, t):
                    continue
                d = read_columns(cfg, t, ["business_id", tc[0]])
                d = pd.DataFrame({"business_id": d["business_id"].to_numpy(), "t": as_datetime(d[tc[0]], fmt).to_numpy()})
                parts.append(d[d["t"].notna() & (d["t"] < t_end)].groupby("business_id")["t"].max())
        if parts:
            ctx.series["last_activity_by_business"] = pd.concat(parts).groupby(level=0).max()
            ctx.notes.append(f"hoạt động gần nhất theo POI: {len(ctx.series['last_activity_by_business']):,} POI")
    return ctx

@dataclass
class TableResult:
    table: str
    n_rows: int
    rules: list = field(default_factory=list)
    aspects: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    profile: dict = field(default_factory=dict)

def grade_of(score: float, good: float, bad: float) -> str:
    if score is None or np.isnan(score):
        return NOTE
    return GOOD if score >= good else (WARN if score >= bad else BAD)

def rule_thresholds(cfg: dict, r: dict) -> tuple[float, float]:
    th = cfg["thresholds"]
    base = th["star"] if r.get("level") == "star" else th["aspect"][r["aspect"]]
    merged = {**base, **(r.get("thresholds") or {})}
    return float(merged["good"]), float(merged["bad"])

def _items(r: dict, df_cols: list[str]):
    """Mở rộng `columns` (list hoặc dict ghi đè tham số) và `columns_prefix` thành [(cột, ghi đè)]."""
    cols, pre = r.get("columns"), r.get("columns_prefix")
    if cols is None and pre is None:
        return None
    items = [(c, {}) for c in cols] if isinstance(cols, list) else [(c, (v or {})) for c, v in (cols or {}).items()]
    if pre:
        have = {c for c, _ in items}
        items += [(c, {}) for c in df_cols if c.startswith(pre) and c not in have]
    return items

def run_rule(r: dict, df: pd.DataFrame, heavy: dict, ctx, ref: dict, t_start, t_end, warnings: list) -> RuleOut | None:
    """Gọi hàm kiểm tra theo `type` của quy tắc; quy tắc nhiều cột thì chạy từng cột rồi gộp."""
    spec = SPECS[r["type"]]
    mk = lambda p: RuleCtx(df=df, p=p, ctx=ctx, ref=ref, t_start=t_start, t_end=t_end, heavy=heavy)
    base = {k: v for k, v in r.items() if k not in ("columns", "columns_prefix")}
    items = _items(r, list(df.columns))
    if items is None:
        need = [base.get(k) for k in ("column", "key", "other", "state")] + list(base.get("keys", []))
        miss = [c for c in need if c and c not in df.columns and c not in heavy]
        if miss:
            warnings.append(f"{r['id']}: bỏ qua vì thiếu cột {miss}")
            return None
        return spec["fn"](mk(base))
    merged = RuleOut(cells={})
    for col, ov in items:
        p = {**base, **ov, "column": col}
        miss = [c for c in [col, p.get("key"), p.get("other"), p.get("state")] if c and c not in df.columns and c not in heavy]
        if miss:
            warnings.append(f"{r['id']}: bỏ qua cột {miss} (không có trong bảng)")
            continue
        out = spec["fn"](mk(p))
        merged.cells.update(out.cells)
        merged.flagged += out.flagged
        merged.metrics += out.metrics
        merged.extra.update(out.extra)
    return merged if (merged.cells or merged.metrics) else None

def _cell_values(df, label, pos):
    if label in df.columns:
        return df[label].iloc[pos].tolist()
    inner = [k.strip() for k in label.strip("()").split(",")]
    if all(k in df.columns for k in inner):
        return ["; ".join(f"{k}={short(df[k].iloc[p], 25)}" for k in inner) for p in pos]
    return [None] * len(pos)

def _label_columns(label: str) -> list[str]:
    return [k.strip() for k in label.strip("()").split(",")]

def rule_inputs(cfg: dict, table: str, r: dict, labels) -> dict[str, list[str]]:
    """Các đầu vào mô hình mà quy tắc có liên quan: {đầu vào: [nhãn ô liên quan]}. `affects` trong quy tắc ghi đè cách suy từ cột."""
    inputs = (cfg.get("model") or {}).get("inputs", {})
    labels = list(labels)
    if "affects" in r:
        return {i: labels for i in (r["affects"] or []) if i in inputs}
    out = {}
    for inp, spec in inputs.items():
        cols = set(spec.get("columns", []))
        hit = [lb for lb in labels if any(f"{table}.{c}" in cols for c in _label_columns(lb))]
        if hit:
            out[inp] = hit
    return out

def exposure_mask(cfg: dict, table: str, df: pd.DataFrame, cells: dict, labels: list[str], ctx) -> np.ndarray | None:
    """Mảng True/False, mỗi phần tử ứng với một bản ghi check-in của mô hình: True nếu bản ghi đó bị lỗi ở các ô `labels`; None nếu bảng không thuộc dữ liệu mô hình."""
    m = cfg.get("model") or {}
    bad = np.zeros(len(df), dtype=bool)
    for lb in labels:
        t = cells[lb]
        if len(t) == len(df):
            bad |= (t == 0)
    if table == m.get("records"):
        return bad if len(bad) == ctx.n_records else None
    key = (m.get("links") or {}).get(table)
    if key is None or key not in df.columns or key not in ctx.rec_codes:
        return None
    cats, codes = ctx.rec_codes[key]
    ids = pd.unique(df[key].to_numpy()[bad])
    hit = cats.get_indexer(pd.Index(ids).dropna())
    return np.isin(codes, hit[hit >= 0])

def evaluate_table(cfg: dict, table: str, df: pd.DataFrame, heavy: dict[str, np.ndarray], ctx) -> TableResult:
    tc, ref = cfg["tables"][table], cfg["reference"]
    res = TableResult(table=table, n_rows=len(df))
    t_start = pd.Timestamp(ref["T_start"])
    t_end = pd.Timestamp(ref["T_ref"]) + pd.Timedelta(days=1)
    n_sample = int(cfg["run"].get("n_sample", 20))
    keys = [k for k in tc.get("keys", []) if k in df.columns]

    for r in tc.get("rules", []):
        rid, aspect, rtype, level = r["id"], r["aspect"], r["type"], r.get("level", "general")
        if rtype not in SPECS:
            raise ValueError(f"{table}.{rid}: type '{rtype}' chưa được hỗ trợ")
        if aspect not in SPECS[rtype]["aspects"]:
            raise ValueError(f"{table}.{rid}: type '{rtype}' chỉ dùng cho {SPECS[rtype]['aspects']}, không phải '{aspect}'")
        if level not in ("star", "general", "report"):
            raise ValueError(f"{table}.{rid}: level '{level}' không hợp lệ")
        try:
            out = run_rule(r, df, heavy, ctx, ref, t_start, t_end, res.warnings)
        except KeyError as e:
            res.warnings.append(f"{rid}: bỏ qua - {e}")
            out = None
        good, bad = rule_thresholds(cfg, r)
        row = {"table": table, "rule_id": rid, "aspect": aspect, "level": level, "scope": r.get("scope", ""),
               "type": rtype, "from_report": r.get("from_report", True), "desc": r.get("desc", ""),
               "n_units": 0, "n_violations": 0, "n_flagged": 0, "score": np.nan, "good": good, "bad": bad,
               "grade": NOTE, "action": "", "top_values": "", "model_inputs": "", "n_exposed": np.nan, "exposure": np.nan}
        if out is None:
            row["grade"] = "BỎ QUA"
            res.rules.append(row)
            continue

        units = viol = 0
        tops = []
        for label, t in out.cells.items():
            units += int((t >= 0).sum())
            n_bad = int((t == 0).sum())
            viol += n_bad
            if not n_bad:
                continue
            pos_all = np.flatnonzero(t == 0)
            if label in df.columns:
                vc = df[label].iloc[pos_all[:200_000]].astype(str).map(lambda x: short(x, 30)).value_counts().head(5)
                tops.append(f"{label}: " + "; ".join(f"{k}×{c}" for k, c in vc.items()))
            pos = pos_all[:n_sample]
            vals = ["<thiếu>"] * len(pos) if label in heavy else _cell_values(df, label, pos)
            ex = out.extra.get(label)
            for i, p in enumerate(pos):
                res.samples.append({"table": table, "rule_id": rid, "aspect": aspect, "row_position": int(p),
                                    "record": "; ".join(f"{k}={short(df[k].iloc[p], 40)}" for k in keys),
                                    "cell": label, "value": short(vals[i]),
                                    "reference_name": ex[0] if ex else None,
                                    "reference_value": short(ex[1][p]) if ex else None})
        for m in out.metrics:
            res.metrics.append({"table": table, "rule_id": rid, **m})

        row.update(n_units=units, n_violations=viol, n_flagged=out.flagged, top_values=" | ".join(tops))
        inp = rule_inputs(cfg, table, r, out.cells.keys())
        row["model_inputs"] = ", ".join(inp)
        if inp and level != "report" and ctx.n_records:
            union = sorted({lb for v in inp.values() for lb in v})
            mask = exposure_mask(cfg, table, df, out.cells, union, ctx)
            if mask is not None:
                row["n_exposed"], row["exposure"] = int(mask.sum()), float(mask.mean())
                for i, lbs in inp.items():
                    mi = mask if lbs == union else exposure_mask(cfg, table, df, out.cells, lbs, ctx)
                    ctx.exposed[i] |= mi
        if units:
            row["score"] = 1 - viol / units
        if level == "report":
            row["grade"] = row["action"] = REPORT
        elif units:
            row["grade"] = grade_of(row["score"], good, bad)
            row["action"] = "Xử lý mọi vi phạm (quy tắc ★)" if (level == "star" and viol) else (
                ACTION[GOOD] if level == "star" else ACTION[row["grade"]])
        res.rules.append(row)

    na = tc.get("not_applicable", {}) or {}
    asp_thr = cfg["thresholds"]["aspect"]
    for aspect in ASPECTS:
        rr = [r for r in res.rules if r["aspect"] == aspect and r["level"] != "report" and r["n_units"] > 0]
        has_report = any(r["aspect"] == aspect and r["level"] == "report" and r["grade"] != "BỎ QUA" for r in res.rules)
        skipped = [r["rule_id"] for r in res.rules if r["aspect"] == aspect and r["grade"] == "BỎ QUA"]
        g, bd = float(asp_thr[aspect]["good"]), float(asp_thr[aspect]["bad"])
        row = {"table": table, "aspect": aspect, "good": g, "bad": bd}
        if not rr:
            why = na.get(aspect) or ("chỉ có quy tắc chỉ báo cáo" if has_report else "CHƯA CẤU HÌNH quy tắc nào")
            if skipped:
                why = f"quy tắc {','.join(skipped)} bị BỎ QUA (thiếu cột/bảng tham chiếu, xem cảnh báo)"
            row.update(status=REPORT if has_report else NOTE, note=why)
            res.aspects.append(row)
            continue
        score = float(np.mean([r["score"] for r in rr]))
        flagged = [r["rule_id"] for r in rr if r["level"] == "star" and r["grade"] == BAD]
        row.update(status="Đo được", n_rules=len(rr), score=score, grade=grade_of(score, g, bd),
                   flagged_rules=",".join(flagged), flag=bool(flagged), min_rule_score=float(min(r["score"] for r in rr)),
                   n_units=sum(r["n_units"] for r in rr), n_violations=sum(r["n_violations"] for r in rr), note=na.get(aspect, ""))
        res.aspects.append(row)
    return res

def impact_frame(cfg: dict, rules: pd.DataFrame, ctx) -> pd.DataFrame:
    """Mỗi đầu vào của mô hình: số bản ghi check-in dính ít nhất một lỗi (gộp các quy tắc xếp hạng) và quy tắc gây ra."""
    m = cfg.get("model") or {}
    if not ctx.n_records or not ctx.exposed:
        return pd.DataFrame()
    rows, anyb = [], np.zeros(ctx.n_records, dtype=bool)
    hit = rules[rules["n_exposed"].fillna(0) > 0] if "n_exposed" in rules else rules.iloc[:0]
    for inp, spec in m.get("inputs", {}).items():
        mask = ctx.exposed.get(inp, np.zeros(ctx.n_records, dtype=bool))
        anyb |= mask
        src = hit[hit["model_inputs"].str.split(", ").apply(lambda xs: inp in xs)]
        rows.append({"input": inp, "columns": ", ".join(spec.get("columns", [])), "used_in": spec.get("used_in", ""),
                     "n_exposed": int(mask.sum()), "exposure": float(mask.mean()),
                     "rules": ", ".join(f"{r.table}.{r.rule_id}" for r in src.itertuples())})
    rows.append({"input": "Bất kỳ đầu vào nào", "columns": "", "used_in": "", "n_exposed": int(anyb.sum()),
                 "exposure": float(anyb.mean()), "rules": ""})
    return pd.DataFrame(rows)

def build_frames(results: list, cfg: dict | None = None, ctx=None) -> dict[str, pd.DataFrame]:
    rules = pd.DataFrame([r for tr in results for r in tr.rules])
    aspects = pd.DataFrame([r for tr in results for r in tr.aspects])
    metrics = pd.DataFrame([r for tr in results for r in tr.metrics])
    samples = pd.DataFrame([r for tr in results for r in tr.samples])
    rows = []
    ok = aspects[aspects["status"] == "Đo được"]
    for a in ASPECTS:
        s = ok[ok["aspect"] == a]
        if len(s) == 0:
            continue
        sc = float(s["score"].mean())
        rows.append({"aspect": a, "n_tables": len(s), "tables": ",".join(s["table"]), "score": sc,
                     "grade": grade_of(sc, float(s["good"].iloc[0]), float(s["bad"].iloc[0])),
                     "flag": bool(s["flag"].any()), "flagged_tables": ",".join(s[s["flag"]]["table"])})
    impact = impact_frame(cfg, rules, ctx) if (cfg is not None and ctx is not None) else pd.DataFrame()
    return {"rules": rules, "aspects": aspects, "dataset": pd.DataFrame(rows), "metrics": metrics,
            "samples": samples, "impact": impact, "n_records": getattr(ctx, "n_records", 0)}

GRADE_COLOR = {GOOD: "#1f9e89", WARN: "#e3a21a", BAD: "#d1495b"}       # màu chấm điểm
ZONE_COLOR = {GOOD: "#dff2ee", WARN: "#fbf0d9", BAD: "#f8e1e5"}        # màu nền vùng xếp hạng
PLOT_RC = {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": LINE,
           "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white"}

def show_fig(fig, scale: float = 2.0):
    """Hiện hình trong notebook với số điểm ảnh gấp `scale` lần nhưng giữ nguyên kích thước hiển thị, để hình nét, không bị mờ."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100 * scale, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    png = buf.getvalue()
    width_px = int.from_bytes(png[16:20], "big")          # chiều rộng ảnh ghi trong header PNG
    display(Image(data=png, width=round(width_px / scale)))

def plot_table(aspects: pd.DataFrame, table: str):
    """Mỗi khía cạnh một hàng: nền chia 3 vùng Tệ / Chú ý / Tốt theo ngưỡng của chính khía cạnh đó, chấm = điểm."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    s = aspects[(aspects["table"] == table) & aspects["aspect"].isin(ASPECTS)].set_index("aspect").reindex(ASPECTS)
    m = s[s["score"].notna()]
    # Trục bắt đầu ngay dưới điểm thấp nhất / ngưỡng Tệ thấp nhất, để các điểm sát 1 không bị dồn vào một chỗ.
    lo = min(m["score"].astype(float).min(), m["bad"].astype(float).min()) if len(m) else 0.9
    lo = max(0.0, np.floor((lo - 0.1 * (1 - lo)) * 200) / 200)
    span = 1 - lo
    y = np.arange(len(ASPECTS))[::-1]

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9.5, 0.7 * len(ASPECTS) + 1.3))
        lab = ax.get_yaxis_transform()        # x theo khung trục (0..1), y theo hàng: nhãn nằm bên trái vùng vẽ
        for yi, a in zip(y, ASPECTS):
            r = s.loc[a]
            v = r["score"]
            if pd.isna(v):
                ax.text(-0.02, yi, a, transform=lab, va="center", ha="right", color=INK, fontsize=10, clip_on=False)
                ax.text(lo + span * 0.01, yi, "không áp dụng" if r["status"] == NOTE else "chỉ báo cáo",
                        va="center", ha="left", color=MUTED, fontsize=9.5, style="italic")
                continue
            flag = not pd.isna(r["flag"]) and bool(r["flag"])
            ax.text(-0.02, yi + 0.03, a, transform=lab, va="bottom", ha="right", color=INK, fontsize=10, clip_on=False)
            ax.text(-0.02, yi - 0.03, f"{vn(v, 6)} - {r['grade']}" + (" ⚑" if flag else ""), transform=lab, va="top", ha="right",
                    color=INK if r["grade"] == BAD else MUTED, fontsize=9, fontweight="bold" if r["grade"] == BAD else "normal", clip_on=False)
            bad, good = max(lo, float(r["bad"])), max(lo, float(r["good"]))
            for x0, x1, g in ((lo, bad, BAD), (bad, good, WARN), (good, 1.0, GOOD)):
                if x1 > x0:
                    ax.barh(yi, x1 - x0, left=x0, height=0.56, color=ZONE_COLOR[g], edgecolor="white", linewidth=1.5, zorder=1)
            ax.scatter([v], [yi], s=110, color=GRADE_COLOR.get(r["grade"], INK), edgecolors="white", linewidths=2, zorder=3, clip_on=False)

        ax.set_xlim(lo, 1)
        ax.set_ylim(-0.55, len(ASPECTS) - 0.45)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}".rstrip("0").rstrip(".").replace(".", ",")))
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", length=3, labelsize=9)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("Điểm khía cạnh (trung bình điểm các quy tắc cùng khía cạnh)", color=MUTED, fontsize=9, labelpad=6)
        fig.text(0.015, 0.985, f"Bảng {table}", ha="left", va="top", color=INK, fontsize=13, fontweight="bold")
        handles = [Patch(facecolor=ZONE_COLOR[g], edgecolor=LINE, label=f"Vùng {g}") for g in (BAD, WARN, GOOD)]
        if s["flag"].fillna(False).astype(bool).any():
            handles.append(Patch(facecolor="none", edgecolor="none", label="⚑ có quy tắc ★ ở mức Tệ"))
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.01), borderaxespad=0, ncol=len(handles), frameon=False,
                  fontsize=9, handlelength=1.2, handleheight=1.0, columnspacing=1.4, labelcolor=MUTED)   # thẳng mép phải với thanh
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        show_fig(fig)

ASPECT_COLOR = dict(zip(ASPECTS, ["#3d5a98", "#e07a5f", "#9c6ade", "#2a9d8f", "#e3a21a", "#7a8699"]))
NA_COLOR = "#eef1f5"


def _pct_fmt(x, _=None):
    return (f"{100 * x:.4g}%").replace(".", ",")


def _clean(ax, keep=("bottom",)):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(sp in keep)


def plot_violations(rules: pd.DataFrame, table: str):
    """Số ô vi phạm của từng quy tắc xếp hạng (thang log), màu theo xếp hạng."""
    from matplotlib.patches import Patch
    r = rules[(rules["level"] != "report") & (rules["n_units"] > 0)].reset_index(drop=True)
    if not len(r):
        return
    y = np.arange(len(r))[::-1]
    nv = r["n_violations"].astype(float).to_numpy()
    top = max(nv.max(), 10)
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9.5, 0.3 * len(r) + 1.4))
        for yi, row, n in zip(y, r.itertuples(), nv):
            if n > 0:
                ax.barh(yi, n - 0.8, left=0.8, height=0.62, color=GRADE_COLOR.get(row.grade, MUTED), zorder=2)
            ax.text(max(n, 0.8) * 1.15, yi, f"{int(n):,}", va="center", ha="left", fontsize=8.5, color=INK if n else MUTED)
        ax.set_xscale("log")
        ax.set_xlim(0.8, top * 8)
        ax.set_yticks(y, [f"{'★ ' if row.level == 'star' else ''}{row.rule_id} - {row.aspect}" for row in r.itertuples()])
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, zorder=0)
        _clean(ax)
        ax.set_xlabel("Số ô vi phạm (thang log; 0 = không vi phạm)", color=MUTED, fontsize=9)
        fig.text(0.015, 0.985, f"Bảng {table}: số ô vi phạm theo quy tắc", ha="left", va="top", color=INK, fontsize=12, fontweight="bold")
        grades = [g for g in (BAD, WARN, GOOD) if (r["grade"] == g).any()]
        fig.legend(handles=[Patch(color=GRADE_COLOR[g], label=g) for g in grades], loc="upper right", bbox_to_anchor=(0.985, 0.995),
                   ncol=len(grades), frameon=False, fontsize=9, labelcolor=MUTED)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (0.3 * len(r) + 1.4)))
        show_fig(fig)


def plot_heatmap(fr: dict):
    """Bảng × khía cạnh: màu nền theo xếp hạng, ô ghi điểm và xếp hạng."""
    from matplotlib.patches import Patch, Rectangle
    asp, ds = fr["aspects"], fr["dataset"]
    rows = list(asp["table"].unique()) + (["Bộ dữ liệu"] if len(ds) else [])
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 1.3))
        for i, t in enumerate(rows):
            for j, a in enumerate(ASPECTS):
                if t == "Bộ dữ liệu":
                    s = ds[ds["aspect"] == a]
                    cell = (s["score"].iloc[0], s["grade"].iloc[0], False) if len(s) else None
                else:
                    x = asp[(asp["table"] == t) & (asp["aspect"] == a)].iloc[0]
                    cell = (x["score"], x["grade"], bool(x["flag"])) if x["status"] == "Đo được" else None
                color = ZONE_COLOR.get(cell[1], NA_COLOR) if cell else NA_COLOR
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", linewidth=3))
                txt = f"{vn(cell[0], 4)}\n{cell[1]}" + (" ⚑" if cell[2] else "") if cell else ("N/A" if a == "Chính xác" or t == "Bộ dữ liệu" else "chỉ báo cáo")
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9.5, color=INK if cell else MUTED,
                        fontweight="bold" if cell and cell[1] == BAD else "normal")
        ax.set_xlim(0, len(ASPECTS))
        ax.set_ylim(len(rows), 0)
        ax.set_xticks(np.arange(len(ASPECTS)) + 0.5, ASPECTS)
        ax.set_yticks(np.arange(len(rows)) + 0.5, rows)
        ax.tick_params(length=0, labelsize=10)
        ax.xaxis.tick_top()
        _clean(ax, keep=())
        fig.legend(handles=[Patch(facecolor=ZONE_COLOR[g], edgecolor=LINE, label=g) for g in (GOOD, WARN, BAD)]
                   + [Patch(facecolor=NA_COLOR, edgecolor=LINE, label="không đo")],
                   loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=MUTED)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        show_fig(fig)


def _label_points(fig, ax, rows: pd.DataFrame, pts: pd.DataFrame):
    """Ghi tên quy tắc cạnh chấm; tránh đè lên nhãn khác và lên các chấm, không bỏ nhãn nào."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    placed = [Bbox.from_bounds(x - 7, y - 7, 14, 14) for x, y in ax.transData.transform(pts[["rate", "y"]].to_numpy())]
    tries = [(dx, dy, ha) for dy in (2, -14, 14, -26, 26, -38, 38) for dx, ha in ((6, "left"), (-6, "right"))]
    for row in rows.sort_values("rate").itertuples():
        for k, (dx, dy, ha) in enumerate(tries):
            t = ax.annotate(f"{row.table}.{row.rule_id}", (row.rate, row.y), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, fontsize=8.5, color=INK,
                            arrowprops=None if abs(dy) < 5 else dict(arrowstyle="-", color=LINE, lw=0.6))
            bb = t.get_window_extent(r)
            if not any(bb.overlaps(b) for b in placed) or k == len(tries) - 1:
                break
            t.remove()
        placed.append(bb)


def plot_impact(fr: dict):
    """Mỗi chấm = một quy tắc có vi phạm: ngang = tỷ lệ ô vi phạm, dọc = tỷ lệ bản ghi check-in của mô hình dính lỗi."""
    r = fr["rules"]
    v = r[(r["n_violations"] > 0) & (r["level"] != "report") & (r["n_units"] > 0)].copy()
    if not len(v):
        return
    v["rate"] = v["n_violations"] / v["n_units"]
    v["exp"] = v["exposure"].fillna(0.0)
    hit = v["exp"] > 0
    pos = v.loc[hit, "exp"]
    y0 = 10 ** (np.floor(np.log10(pos.min())) - 1) if len(pos) else 1e-6
    v["y"] = np.where(hit, v["exp"], y0)
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axhspan(y0 / 3, y0 * 3, color="#f3f5f8", zorder=0)
        ax.scatter(v.loc[~hit, "rate"], v.loc[~hit, "y"], s=55, color=NEUTRAL, edgecolors="white", linewidths=1.5, zorder=3,
                   label="không làm hỏng bản ghi nào của mô hình")
        ax.scatter(v.loc[hit, "rate"], v.loc[hit, "y"], s=70, color="#3d5a98", edgecolors="white", linewidths=1.5, zorder=4,
                   label="làm hỏng bản ghi của mô hình")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(y0 / 3, max(1.0, pos.max() * 2) if len(pos) else 1)
        ax.xaxis.set_major_formatter(_pct_fmt)
        ax.yaxis.set_major_formatter(lambda x, _: "0" if np.isclose(x, y0) else _pct_fmt(x))
        ax.set_yticks([t for t in ax.get_yticks() if t > y0 * 3] + [y0])
        ax.set_ylim(y0 / 3, max(1.0, pos.max() * 2) if len(pos) else 1)
        ax.grid(color=GRID, zorder=0)
        _clean(ax, keep=("bottom", "left"))
        ax.set_xlabel("Tỷ lệ ô vi phạm của quy tắc (thang log)", color=MUTED, fontsize=9)
        ax.set_ylabel("Tỷ lệ bản ghi check-in dính lỗi (thang log)", color=MUTED, fontsize=9)
        fig.text(0.015, 0.985, "Lỗi nhiều chưa chắc ảnh hưởng mô hình nhiều", ha="left", va="top", color=INK, fontsize=12, fontweight="bold")
        ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=MUTED)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        _label_points(fig, ax, pd.concat([v[hit].nlargest(8, "exp"), v[~hit].nlargest(5, "rate")]), v)
        show_fig(fig)



def load_config(data_dir: str | None = None, snapshot: str | None = None, path: Path = CONFIG_PATH) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    cfg["_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if data_dir:
        cfg["run"]["data_dir"] = str(data_dir)
    if snapshot:
        cfg["reference"]["T_ref"] = pd.Timestamp(snapshot).strftime("%Y-%m-%d")
    now = datetime.now()
    cfg["_run"] = {"run_id": now.strftime("%Y%m%d-%H%M%S") + "_" + cfg["reference"]["T_ref"],
                   "run_at": now.isoformat(timespec="seconds")}
    missing = [t for t in cfg["tables"] if not table_path(cfg, t).exists()]
    if missing:
        print(f"Không thấy file của bảng {missing} trong {cfg['run']['data_dir']}")
    return cfg

def do_bang(cfg: dict, table: str, ctx) -> TableResult:
    df, heavy = load_table(cfg, table)
    tr = evaluate_table(cfg, table, df, heavy, ctx)
    from .giam_sat import profile_table
    tr.profile = profile_table(cfg, table, df)
    return tr

def tong_hop(cfg: dict, kq: dict, ctx) -> dict:
    return build_frames(list(kq.values()), cfg, ctx)

def do_tat_ca(cfg: dict, tables: list[str] | None = None) -> tuple[dict, dict, Context]:
    ctx = build_context(cfg)
    kq = {t: do_bang(cfg, t, ctx) for t in (tables or cfg["tables"])}
    return kq, tong_hop(cfg, kq, ctx), ctx

def vn(x, d=6) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:.{d}f}".replace(".", ",")

def pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{100 * x:.4f}%".replace(".", ",")

def md(lines):
    display(Markdown("\n".join(lines)))

def hien_quy_tac(cfg: dict):
    rows = []
    for t, tc in cfg["tables"].items():
        for a in ASPECTS:
            rs = [r for r in tc.get("rules", []) if r["aspect"] == a]
            na = (tc.get("not_applicable") or {}).get(a)
            if rs:
                rows.append(f"| {t} | {a} | " + ", ".join(("★ " if r.get("level") == "star" else "") + r["id"] for r in rs) + " |")
            elif na:
                rows.append(f"| {t} | {a} | N/A: {na} |")
    md(["| Bảng | Khía cạnh | Quy tắc |", "|---|---|---|"] + rows)
    md(["", "| Loại kiểm tra | Ô True khi | Ô False khi | Ô N/A khi |", "|---|---|---|---|"]
       + [f"| `{k}` | {s['true']} | {s['false']} | {s['na']} |" for k, s in SPECS.items()])


def hien_bang(tr: TableResult):
    L = ["| Mã | Khía cạnh | Quy tắc | Ô xét | Vi phạm | Điểm | Xếp hạng | Đầu vào mô hình |", "|---|---|---|---:|---:|---:|---|---|"]
    for r in tr.rules:
        extra = f" (⚠ {int(r['n_flagged']):,} ô cần kiểm chứng)" if r.get("n_flagged") else ""
        L.append(f"| {'★ ' if r['level'] == 'star' else ''}{r['rule_id']} | {r['aspect']} | {r['desc']}{extra} | "
                 f"{int(r['n_units']):,} | {int(r['n_violations']):,} | {vn(r['score'])} | {r['grade']} | {r['model_inputs'] or '-'} |")
    md([f"**{tr.table}**: {tr.n_rows:,} dòng"] + [f"⚠ {w}" for w in tr.warnings] + [""] + L)
    plot_table(pd.DataFrame(tr.aspects), tr.table)
    plot_violations(pd.DataFrame(tr.rules), tr.table)


def hien_diem(fr: dict):
    asp, ds = fr["aspects"], fr["dataset"]
    L = ["| Bảng | " + " | ".join(ASPECTS) + " |", "|---|" + "---:|" * len(ASPECTS)]
    for t in asp["table"].unique():
        cells = []
        for a in ASPECTS:
            r = asp[(asp.table == t) & (asp.aspect == a)].iloc[0]
            cells.append(f"{vn(r.score)} - {r.grade}" + (" ⚑" if r.flag else "") if r.status == "Đo được"
                         else ("N/A" if r.status == NOTE else "chỉ báo cáo"))
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    if len(ds):
        L.append("| **Bộ dữ liệu** | " + " | ".join(
            (lambda s: f"{vn(s.score.iloc[0])} - {s.grade.iloc[0]}" if len(s) else "-")(ds[ds.aspect == a]) for a in ASPECTS) + " |")
    plot_heatmap(fr)
    md(L)


def hien_anh_huong(fr: dict, cfg: dict):
    imp, rules = fr["impact"], fr["rules"]
    if not len(imp):
        md(["Không tính được: thiếu bảng bản ghi check-in của mô hình."])
        return
    m = cfg["model"]
    md([f"Bản ghi check-in của mô hình lấy từ bảng **{m['records']}** ({fr['n_records']:,} bản ghi).", "",
        "| Đầu vào | Cột dữ liệu thô | Dùng ở đâu trong mô hình | Bản ghi dính lỗi | Tỷ lệ | Quy tắc gây ra |", "|---|---|---|---:|---:|---|"]
       + [f"| {r.input} | {r.columns} | {r.used_in} | {int(r.n_exposed):,} | {pct(r.exposure)} | {r.rules or '-'} |" for r in imp.itertuples()])
    plot_impact(fr)
    v = rules[(rules.n_violations > 0) & (rules.level != "report")]
    hit = (v.model_inputs.fillna("") != "") & (v.n_exposed.fillna(1) > 0)
    use = v[hit].sort_values("exposure", ascending=False)
    md(["", "**Quy tắc làm hỏng bản ghi của mô hình:**", "",
        "| Bảng | Mã | Khía cạnh | Điểm | Xếp hạng | Đầu vào | Bản ghi dính lỗi | Tỷ lệ |", "|---|---|---|---:|---|---|---:|---:|"]
       + [f"| {r.table} | {'★ ' if r.level == 'star' else ''}{r.rule_id} | {r.aspect} | {vn(r.score)} | {r.grade} | {r.model_inputs} | "
          f"{'-' if pd.isna(r.n_exposed) else f'{int(r.n_exposed):,}'} | {pct(r.exposure)} |" for r in use.itertuples()])
    md(["", "**Có vi phạm nhưng không làm hỏng bản ghi nào của mô hình** (cột mô hình không dùng, hoặc POI/user không có check-in): "
        + (", ".join(f"{r.table}.{r.rule_id} ({r.grade})" for r in v[~hit].itertuples()) or "không có")])


def hien_can_xu_ly(fr: dict):
    rules = fr["rules"]
    need = rules[(rules.grade == BAD) | (rules.grade == WARN) | ((rules.level == "star") & (rules.n_violations > 0))]
    need = need.assign(_o=need.grade.map({BAD: 0, WARN: 2}).fillna(1)).sort_values(["_o", "n_violations"], ascending=[True, False])
    L = ["| Bảng | Mã | Khía cạnh | Vi phạm | Điểm | Xếp hạng | Đầu vào mô hình | Hướng xử lý | Giá trị vi phạm phổ biến |",
         "|---|---|---|---:|---:|---|---|---|---|"]
    L += [f"| {r.table} | {'★ ' if r.level == 'star' else ''}{r.rule_id} | {r.aspect} | {int(r.n_violations):,} | {vn(r.score)} | "
          f"{r.grade} | {r.model_inputs or '-'} | {r.action} | {r.top_values or '-'} |" for r in need.itertuples()]
    md(L if len(need) else ["Không có quy tắc cần xử lý."])
    L = [f"- {r.table} - {r.rule_id} ({r.desc}): {int(r.n_violations):,}/{int(r.n_units):,} ô, tỷ lệ đạt {vn(r.score, 4)}"
         for r in rules[(rules.level == "report") & (rules.n_units > 0)].itertuples()]
    L += [f"- {m.table} - {m.rule_id} ({m.metric}): {vn(m.value, 4)} ({m.numerator:,.0f}/{m.denominator:,.0f}); {m.note}"
          for m in fr["metrics"].itertuples()]
    md(["", "**Chỉ báo cáo (không xếp hạng):**"] + (L or ["không có"]))


def hien_o_loi(fr: dict):
    s = fr["samples"]
    cols = ["rule_id", "record", "cell", "value", "reference_name", "reference_value"]
    if not len(s):
        md(["Không có ô lỗi."])
    for t, g in s.groupby("table", sort=False):
        display(HTML(f"<details><summary><b>{t}</b>: {len(g)} ô lỗi mẫu (bấm để mở)</summary>"
                     + g[cols].to_html(index=False, max_rows=None, na_rep="") + "</details>"))
