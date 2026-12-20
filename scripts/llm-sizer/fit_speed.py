#!/usr/bin/env python3
"""Fit the fixed-cost speed model and judge it on rows it never saw.

Inputs   public/data/llm-sizer/benchmarks.json   (chip profiles: t0 and effective bandwidth, dense llama.cpp rows only)
         public/data/llm-sizer/validation.json   (architecture costs, runtime factors; train / holdout split)
         public/data/llm-sizer/machines.json     (spec bandwidth per chip, the denominator of the effective-bandwidth ratio)
Library  calibrate.py imports fit_floor_profiles / fit_speed_model and writes the result into factors.json.
CLI      python3 scripts/llm-sizer/fit_speed.py [--report] [--memory] [--emit-cases PATH]

Pure Python (the CI environment installs only requirements-dev.txt). Deterministic: the same inputs give the same bytes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict

from common import PUBLIC_DATA_DIR, log
from speed_model import (ARCH_CLASSES, CONTEXT_UNIT, EXPERT_LAYER_GROUPS, MLX_CONTEXT_GROUPS, MLX_GROUPS, SPARSE_OWN_TERMS, arch_class, attended_tokens, decode_ms,
                         expert_layer_rate, expert_ratio, expert_ratio_key, gb_per_token, generation_number, legacy_tok_s, log_err, mlx_context_group, mlx_expert_ms, mlx_group,
                         platform_of, quant_family, read_factor, sparse_budget, sparse_own_key, table_on_ssd_gb)

# ---- gate and provisional values (METHODOLOGY §6.1) ---------------------------------------------------------
GATE_HOLDOUT_MEDIAN = math.log(1.25)      # median |ln(pred/meas)| on held-out A/B rows
GATE_NO_WORSE = math.log(1.30)            # no A/B row may get worse than the multiplier model by more than this
MIN_ROWS_TO_FIT = 2                       # a class or group with fewer rows keeps its provisional value, labelled assumed
# looped (Inkling 2 Mini): no benchmark is published yet. 32 ms is what owners' llama.cpp reports of November 2026 leave after the
# read and the chip's own cost (about 18 tok/s on an M1 Max, 20 to 23 on M3 Ultra and M5 Max: the same pace on every Mac, so not the memory)
PROVISIONAL_COST_MS = {"dense": 0.0, "moe": 3.0, "moe_hybrid": 7.0, "moe_latent": 17.0, "deepseek_v4": 30.0, "flash_next": 12.0, "looped": 32.0}
PROVISIONAL_MLX = {"dense": 1.0, "small_active_moe_m4plus": 0.5, "small_active_moe_pre_m4": 1.3, "moe_other": 0.9}
PROVISIONAL_READ_KQUANT = 1.25
# latent-attention decode has no clean long-context measurement yet (the one anecdote ran under memory pressure);
# until one exists the slope is the modest one measured on hybrid models, and the About page says so
PROVISIONAL_ATTN = {"gqa": 0.0, "mla": 5.0, "latent": 5.0}
PROVISIONAL_MLX_ATTN = 4.0                # per 32K, before any MLX long-context row is fitted; the M5 group falls back to the pre-M5 fit
PROVISIONAL_MLX_INDEX = 0.5               # per 32K, a sparse model's index pass before any of its long-context MLX rows is fitted
CLAMP_READ = (1.0, 1.4)
CLAMP_MLX = (0.3, 1.6)
SHORT_CONTEXT = 8192
# An architecture's own expert-layer ratio on a chip none of its rows ran on, where a paired comparison says the generic
# rate does not apply (0.21). Qwen 4 on the M5 Ultra: the oMLX board's 64-core M5 Ultra wrote 207.2 tok/s and the 40-core
# M5 Max 166.8 with the same oQ4e-mtp file, MTP on, at 1K (sessions 4tahfkqb and z5gi0tqt), 1.24 times; the plain M5 Max
# time ÷ 1.24 leaves the Ultra's 40 expert layers at 0.50 of the M5 rate. The generic rate put the Ultra below the Max.
ASSUMED_ARCH_RATIOS = {
    "qwen4_moe": {"M5 Ultra": {"value": 0.5, "n": 0, "source": "assumed",
                               "note": "the 64-core M5 Ultra wrote 1.24x the 40-core M5 Max with the same oQ4e-mtp file and MTP on at 1K (oMLX 4tahfkqb, z5gi0tqt); the plain M5 Max time divided by that"}},
}
ASSUMED_PROFILES = {
    "M5 Ultra": {"b_eff_ratio": 0.85, "t0_ms": 1.5, "tier": "ultra", "generation": "M5",
                 "note": "unmeasured: 85 % of spec bandwidth (the Ultra tier's share) and the M5 generation's fixed cost; replace when measured"},
}


def chip_key(chip: str) -> str:
    return re.sub(r"\s*\(.*\)\s*$", "", chip).strip()


def tier_of(chip: str) -> str:
    c = chip.lower()
    if "spark" in c or "gb10" in c:
        return "spark"
    if "ultra" in c:
        return "ultra"
    if "max" in c:
        return "max"
    if "pro" in c:
        return "pro"
    return "base"


def generation_of(chip: str) -> str | None:
    m = re.match(r"^(M\d+)", chip.strip(), re.I)
    return m.group(1).upper() if m else None


def med(xs: list[float], nd: int = 3) -> float:
    return round(statistics.median(xs), nd)


def ols(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least squares y = a + b·x; two points give the exact line."""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    b = sxy / sxx
    return my - b * mx, b


# ---- chip profiles ---------------------------------------------------------------------------------------------
def spec_bandwidth(machines: list[dict]) -> dict[str, list[float]]:
    """The catalog's spec bandwidths per chip key (a chip can have several GPU bins: M4 Max 410 and 546)."""
    out: dict[str, set[float]] = defaultdict(set)
    for m in machines:
        out[chip_key(m["chip"])].add(float(m["bandwidth_gbs"]))
        if m.get("platform") == "cuda" and ("spark" in (m.get("family", "") + m["chip"]).lower()):
            out["DGX Spark"].add(float(m["bandwidth_gbs"]))
    return {k: sorted(v) for k, v in out.items()}


def catalog_bandwidth(chip: str, bw: float, spec_bw: dict[str, list[float]]) -> float:
    """The catalog figure a benchmark row's bandwidth stands for: the nearest bin within 5 % (800 → 819 for the M3 Ultra), else the row's own."""
    for cand in spec_bw.get(chip_key(chip), []):
        if abs(cand - bw) / cand <= 0.05:
            return cand
    return bw


def fit_floor_profiles(rows: list[dict], spec_bw: dict[str, list[float]]) -> tuple[dict, list[dict]]:
    """t0 (ms) and effective bandwidth per chip from dense llama.cpp rows at short context: 1000/tg against GB read.
    Returns (profiles by chip key, bin checks). The profile is the highest-bandwidth group of a chip; other GPU bins
    are fitted too and reported as a check that the ratio transfers."""
    groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in rows:
        if r["runtime"] != "llama.cpp-gguf" or r["accel"] != "none" or not r.get("tg") or not r.get("weights_gb"):
            continue
        if r.get("active_weights_gb") or (r.get("context_tokens") or 0) > 4096:
            continue
        groups[(r["chip"], float(r["bandwidth_gbs"]))].append(r)
    fits: dict[tuple[str, float], dict] = {}
    for (chip, bw), rs in groups.items():
        if len({r["weights_gb"] for r in rs}) < 2:
            continue
        pts = [(float(r["weights_gb"]), 1000.0 / r["tg"]) for r in rs]
        t0, slope = ols(pts)
        notes: list[str] = []
        if t0 < 0:
            notes.append(f"intercept {t0:.2f} ms clamped to 0")
            t0 = 0.0
        b_eff = 1000.0 / slope
        spec = catalog_bandwidth(chip, bw, spec_bw)
        ratio = b_eff / spec
        if ratio > 1.05:
            notes.append(f"effective bandwidth {b_eff:.0f} GB/s exceeds the spec {spec:.0f}")
        errs = [abs(1000.0 / (t0 + slope * x) / (1000.0 / y) - 1) for x, y in pts]
        fits[(chip, bw)] = {"t0_ms": round(t0, 2), "b_eff_gbs": round(b_eff, 1), "b_eff_ratio": round(ratio, 3), "fit_n": len(rs),
                            "fit_max_err_pct": round(100 * max(errs), 1), "bandwidth_gbs": bw, "spec_bandwidth_gbs": spec, "notes": notes}
    profiles: dict[str, dict] = {}
    bin_checks: list[dict] = []
    for chip in {c for c, _ in fits}:
        bins = sorted([bw for c, bw in fits if c == chip], reverse=True)
        top = fits[(chip, bins[0])]
        profiles[chip] = top
        for bw in bins[1:]:
            own = fits[(chip, bw)]
            bin_checks.append({"chip": chip, "bandwidth_gbs": bw, "own_ratio": own["b_eff_ratio"], "profile_ratio": top["b_eff_ratio"],
                               "own_t0_ms": own["t0_ms"], "profile_t0_ms": top["t0_ms"]})
    return profiles, sorted(bin_checks, key=lambda b: (b["chip"], b["bandwidth_gbs"]))


def tier_profiles(profiles: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for t in ("base", "pro", "max", "ultra", "spark"):
        rs = [p for c, p in profiles.items() if tier_of(c) == t]
        if rs:
            out[t] = {"b_eff_ratio": med([p["b_eff_ratio"] for p in rs]), "t0_ms": med([p["t0_ms"] for p in rs], 2), "n_chips": len(rs)}
    return out


def assumed_profiles(tiers: dict[str, dict]) -> dict[str, dict]:
    out = {k: dict(v) for k, v in ASSUMED_PROFILES.items()}
    if "base" in tiers:
        out["M6"] = {"b_eff_ratio": tiers["base"]["b_eff_ratio"], "t0_ms": tiers["base"]["t0_ms"], "tier": "base", "generation": "M6", "note": "base-tier medians until measured"}
    if "pro" in tiers:
        out["M6 Pro"] = {"b_eff_ratio": tiers["pro"]["b_eff_ratio"], "t0_ms": tiers["pro"]["t0_ms"], "tier": "pro", "generation": "M6", "note": "pro-tier medians until measured"}
    return out


def resolve_profile(chip: str, profiles: dict, assumed: dict, tiers: dict) -> tuple[dict | None, str]:
    k = chip_key(chip)
    if k in profiles:
        return profiles[k], "measured"
    if k in assumed:
        return assumed[k], "assumed"
    t = tiers.get(tier_of(k))
    return (t, "tier") if t else (None, "none")


# ---- the validation rows -----------------------------------------------------------------------------------------
def prepare(rows: list[dict], profiles: dict, assumed: dict, tiers: dict) -> list[dict]:
    out = []
    for r in rows:
        if r.get("kind") != "speed":
            continue
        prof, src = resolve_profile(r["chip"], profiles, assumed, tiers)
        if prof is None:
            continue
        arch = r["arch"]
        cls = arch_class(arch, arch.get("arch_cost_class"))
        rt = "mlx" if r["runtime"] in ("mlx", "ollama-mlx") else "gguf"
        fam = quant_family(r["quant_label"], "mlx" if rt == "mlx" else "gguf")
        budget = sparse_budget(arch)
        gb = gb_per_token(r["active_params_b"], r["bits"], arch["kv_bytes_per_token_8bit"], r.get("kv_bits", 16), attended_tokens(r["context_tokens"], rt, budget))
        out.append({**r, "_profile": prof, "_profile_source": src, "_cls": cls, "_rt": rt, "_fam": fam, "_gb": gb, "_platform": platform_of(r["chip"]), "_budget": budget,
                    "_group": mlx_group(cls, r["active_params_b"], r["chip"]), "_mlx_ctx": mlx_context_group(r["chip"]), "_attn": arch.get("attention") or "gqa",
                    "_is_moe": (arch.get("experts_total") or 0) > 1, "_meas_ms": 1000.0 / r["tg"], "_model_type": arch.get("model_type"),
                    "_table_ssd": r.get("ngram_table") == "ssd", "_series": r.get("series") or r["submission_id"],
                    "_moe_layers": (arch.get("moe_layers") or arch.get("layers")) if (arch.get("experts_total") or 0) > 1 else None})
    return out


def check_split(rows: list[dict]) -> None:
    by_sub: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_sub[r["submission_id"]].add(r["split"])
    bad = {s: sorted(v) for s, v in by_sub.items() if len(v - {"report"}) > 1}
    if bad:
        raise SystemExit(f"validation.json: submissions straddle the train/holdout split: {bad}")


def fitted(values: list[float], provisional: float, clamp: tuple[float, float] | None = None, nd: int = 2) -> dict:
    if len(values) >= MIN_ROWS_TO_FIT:
        v = statistics.median(values)
        if clamp:
            v = min(clamp[1], max(clamp[0], v))
        return {"value": round(v, nd), "n": len(values), "source": "fitted", "range": [round(min(values), nd), round(max(values), nd)]}
    return {"value": provisional, "n": len(values), "source": "assumed"}


def decode_row(r: dict, sm: dict) -> float:
    """decode_ms for a prepared row."""
    return decode_ms(r["_profile"], r["bandwidth_gbs"], r["_gb"], r["_fam"], r["_cls"], r["_rt"], r["_group"], r["_attn"], r["context_tokens"], sm,
                     r["_platform"], r["_mlx_ctx"], r["chip"], r["_moe_layers"], r["_budget"], r["_model_type"], r["_table_ssd"])


def fit_expert_layer(train: list[dict], sm: dict) -> dict:
    """The expert-layer rule for small mixtures on MLX: ms per expert layer per chip generation, the median over the
    short-context MLX rows of those groups of (measured − read − context cost) ÷ expert layers. A generation with fewer
    than MIN_ROWS_TO_FIT rows has no rate of its own and borrows the previous generation's (speed_model.py:expert_layer_rate).
    Rows of an architecture in EXPERT_LAYER_OWN_RATIO stay out of the generations' fit; each such architecture gets the
    median of its rows' rate ÷ their generation's fitted rate (by_architecture), so its own runs move nothing else."""
    by: dict[str, list[float]] = defaultdict(list)
    own: dict[str, list[dict]] = defaultdict(list)

    def per_layer(r: dict) -> float:
        read = r["_gb"] / (r["_profile"]["b_eff_ratio"] * r["bandwidth_gbs"]) * 1000
        attended = attended_tokens(r["context_tokens"], "mlx", r["_budget"])
        ctx = sm["mlx"]["attention_ms_per_32k"][r["_mlx_ctx"]]["value"] * attended / 32768
        return (r["_meas_ms"] - read - ctx) / r["_moe_layers"]

    for r in train:
        if r["_rt"] != "mlx" or r["_group"] not in EXPERT_LAYER_GROUPS or r["context_tokens"] > SHORT_CONTEXT or not r["_moe_layers"]:
            continue
        g = generation_number(r["chip"])
        if g is None:
            continue
        key = expert_ratio_key(r["_model_type"])
        if key:
            # its ratio is set by runs that pay neither the index step nor the SSD table read (0.21): those are fitted after
            if (r["_budget"] is None or r["context_tokens"] <= r["_budget"]) and not r["_table_ssd"]:
                own[key].append(r)
            continue
        by[f"M{g}"].append(per_layer(r))
    rates = {g: fitted(v, 0.0, nd=3) for g, v in sorted(by.items(), key=lambda kv: int(kv[0][1:]))}
    out = {"ms_per_layer": {g: t for g, t in rates.items() if t["source"] == "fitted"}, "n": sum(len(v) for v in by.values()),
           "rows_by_generation": {g: len(v) for g, v in sorted(by.items(), key=lambda kv: int(kv[0][1:]))}, "groups": list(EXPERT_LAYER_GROUPS)}
    if out["ms_per_layer"]:
        by_arch = {}
        for key, rs in sorted(own.items()):
            ratios = [per_layer(r) / expert_layer_rate(out, r["chip"]) for r in rs]
            by_arch[key] = {**fitted(ratios, 1.0), "chips": sorted({r["chip"] for r in rs})}
            if key in ASSUMED_ARCH_RATIOS:
                by_arch[key]["by_chip"] = {c: dict(v) for c, v in ASSUMED_ARCH_RATIOS[key].items()}
        if by_arch:
            out["by_architecture"] = by_arch
    return out


def fit_sparse_own(train: list[dict], sm: dict) -> dict:
    """An architecture's own sparse-attention terms on MLX (0.21), for each one in SPARSE_OWN_TERMS with rows. Its rows are
    compared with the model without these terms (decode_ms without its entry: read, fixed cost with its own expert-layer
    ratio, attention over the budget):
      - ssd_table_ms: the median excess of its short rows (within the budget) run with the n-gram table on the SSD, on the
        chips where its own ratio was fitted on rows with the table in memory, so the pair is like for like;
      - per chip generation, over each series of rows from one machine and setup: index_ms_per_32k, the common slope of
        the excess against the context past the budget; step_ms, each series' intercept above the budget less the excess
        of its own short rows, so a series' level error cancels, the median over series.
    A generation with no series of its own takes the smallest fitted value at run time, marked provisional
    (speed_model.py:generation_term)."""
    out: dict[str, dict] = {}
    el = sm["mlx"].get("expert_layer") or {}
    for key in SPARSE_OWN_TERMS:
        rs = [r for r in train if r["_rt"] == "mlx" and r["_budget"] is not None and sparse_own_key(r["_model_type"]) == key]
        if not rs:
            continue
        bare = {**sm, "mlx": {**sm["mlx"], "sparse_by_architecture": {k: v for k, v in (sm["mlx"].get("sparse_by_architecture") or {}).items() if k != key}}}
        ssd_vals = [r["_meas_ms"] - decode_row(r, bare) for r in rs
                    if r["_table_ssd"] and r["context_tokens"] <= r["_budget"] and expert_ratio(el, r["chip"], r["_model_type"]) != 1.0]
        ssd = fitted(ssd_vals, 0.0)
        series: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in rs:
            g = generation_of(r["chip"])
            if g:
                series[(g, r["_series"])].append(r)
        sxx: dict[str, float] = defaultdict(float)
        sxy: dict[str, float] = defaultdict(float)
        n_long: dict[str, int] = defaultdict(int)
        prepared = []
        for (g, name), srs in sorted(series.items()):
            excess = [(r, r["_meas_ms"] - decode_row(r, bare) - (ssd["value"] if r["_table_ssd"] else 0.0)) for r in srs]
            long_pts = [(r["context_tokens"] / CONTEXT_UNIT, e) for r, e in excess if r["context_tokens"] > r["_budget"]]
            short = [e for r, e in excess if r["context_tokens"] <= r["_budget"]]
            prepared.append((g, name, long_pts, short))
            if len(long_pts) >= 2:
                mx = sum(x for x, _ in long_pts) / len(long_pts)
                my = sum(y for _, y in long_pts) / len(long_pts)
                sxx[g] += sum((x - mx) ** 2 for x, _ in long_pts)
                sxy[g] += sum((x - mx) * (y - my) for x, y in long_pts)
                n_long[g] += len(long_pts)
        index: dict[str, dict] = {}
        steps: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for g in sorted(sxx, key=lambda k: int(k[1:])):
            if sxx[g] > 0 and n_long[g] >= MIN_ROWS_TO_FIT:
                index[g] = {"value": round(max(0.0, sxy[g] / sxx[g]), 2), "n": n_long[g], "source": "fitted"}
        for g, name, long_pts, short in prepared:
            if g not in index or not long_pts or not short:
                continue
            slope = index[g]["value"]
            a = sum(y for _, y in long_pts) / len(long_pts) - slope * sum(x for x, _ in long_pts) / len(long_pts)
            steps[g].append((a - sum(short) / len(short), len(long_pts) + len(short)))
        step = {g: {"value": round(max(0.0, statistics.median(v for v, _ in vs)), 2), "n": sum(n for _, n in vs), "source": "fitted",
                    **({"range": [round(min(v for v, _ in vs), 2), round(max(v for v, _ in vs), 2)]} if len(vs) > 1 else {})}
                for g, vs in sorted(steps.items(), key=lambda kv: int(kv[0][1:]))}
        if not index:
            continue
        out[key] = {"ssd_table_ms": ssd, "step_ms": step, "index_ms_per_32k": index,
                    "rule": "a chip generation without its own value takes the smallest fitted one as a floor, marked provisional; a chip whose generation cannot be read takes the largest"}
    return out


def fit_speed_model(profiles: dict, assumed: dict, tiers: dict, validation: dict, legacy: dict | None) -> tuple[dict, dict]:
    """Coordinate-descent fit of the architecture costs and runtime factors on the train split; evaluation on every split.
    Returns (speed_model block for factors.json, report dict)."""
    rows = prepare(validation["rows"], profiles, assumed, tiers)
    check_split(validation["rows"])
    train = [r for r in rows if r["split"] == "train" and r["grade"] in ("A", "B")]
    sm = {
        "read_factor": {f: {"value": 1.0, "source": "definition"} for f in ("q4_0", "q8_0", "f16", "mxfp4", "mlx")},
        "architecture_cost_ms": {c: {"value": PROVISIONAL_COST_MS[c], "n": 0, "source": "assumed"} for c in ARCH_CLASSES},
        "attention_ms_per_32k": {a: {"value": PROVISIONAL_ATTN[a], "n": 0, "source": "assumed"} for a in ("gqa", "mla", "latent")},
        "mlx": {"overhead_factor": {g: {"value": PROVISIONAL_MLX[g], "n": 0, "source": "assumed"} for g in MLX_GROUPS},
                "attention_ms_per_32k": {g: {"value": PROVISIONAL_MLX_ATTN, "n": 0, "source": "assumed"} for g in MLX_CONTEXT_GROUPS},
                "index_ms_per_32k": {g: {"value": PROVISIONAL_MLX_INDEX, "n": 0, "source": "assumed"} for g in MLX_CONTEXT_GROUPS}},
    }
    sm["read_factor"]["gguf_kquant"] = {"value": PROVISIONAL_READ_KQUANT, "n": 0, "source": "assumed"}
    sm["architecture_cost_ms"]["dense"] = {"value": 0.0, "n": 0, "source": "definition"}
    sm["attention_ms_per_32k"]["gqa"] = {"value": 0.0, "n": 0, "source": "definition"}
    sm["mlx"]["overhead_factor"]["dense"] = {"value": 1.0, "n": 0, "source": "definition"}

    def parts(r: dict) -> tuple[float, float, float, float]:
        p = r["_profile"]
        b_eff = p["b_eff_ratio"] * r["bandwidth_gbs"]
        read1 = r["_gb"] / b_eff * 1000  # read at factor 1.0
        return p["t0_ms"], read1, sm["architecture_cost_ms"][r["_cls"]]["value"], r["context_tokens"] / 32768

    for _ in range(3):
        # 1. K-quant read penalty: dense GGUF K-quant rows at short context, on Metal (no CUDA K-quant row exists,
        #    so the factor is scoped to Apple silicon and the Spark reads K-quants at the plain rate)
        vals = []
        for r in train:
            if r["_rt"] == "gguf" and r["_fam"] == "gguf_kquant" and r["_cls"] == "dense" and r["context_tokens"] <= SHORT_CONTEXT and r["_platform"] == "apple":
                t0, read1, _, _ = parts(r)
                vals.append((r["_meas_ms"] - t0) / read1)
        sm["read_factor"]["gguf_kquant"] = {**fitted(vals, PROVISIONAL_READ_KQUANT, CLAMP_READ), "platforms": ["apple"]}
        # 2. architecture costs: GGUF rows of each class at short context
        for cls in ARCH_CLASSES:
            if cls == "dense":
                continue
            vals = []
            for r in train:
                if r["_rt"] == "gguf" and r["_cls"] == cls and r["context_tokens"] <= SHORT_CONTEXT:
                    t0, read1, _, _ = parts(r)
                    vals.append(max(0.0, r["_meas_ms"] - read1 * read_factor(sm, r["_fam"], r["_platform"]) - t0))
            sm["architecture_cost_ms"][cls] = fitted(vals, PROVISIONAL_COST_MS[cls], nd=1)
        # 3. attention cost per 32K for latent attention: GGUF rows past the short context
        for attn in ("mla", "latent"):
            vals = []
            for r in train:
                if r["_rt"] == "gguf" and r["_attn"] == attn and r["context_tokens"] > SHORT_CONTEXT:
                    t0, read1, cost, units = parts(r)
                    vals.append(max(0.0, (r["_meas_ms"] - read1 * read_factor(sm, r["_fam"], r["_platform"]) - t0 - cost) / units))
            sm["attention_ms_per_32k"][attn] = fitted(vals, PROVISIONAL_ATTN[attn], nd=1)
        # 4. MLX overhead per group: MLX rows at short context, factor on the fixed cost (an architecture with its own
        #    expert-layer ratio stays out, so its rows move nothing but that ratio)
        for g in MLX_GROUPS:
            if g == "dense":
                continue
            vals = []
            for r in train:
                if r["_rt"] == "mlx" and r["_group"] == g and r["context_tokens"] <= SHORT_CONTEXT and not expert_ratio_key(r["_model_type"]):
                    t0, read1, cost, _ = parts(r)
                    if t0 + cost > 0:
                        vals.append((r["_meas_ms"] - read1) / (t0 + cost))
            sm["mlx"]["overhead_factor"][g] = fitted(vals, PROVISIONAL_MLX[g], CLAMP_MLX)
        # the dense MLX factor is fitted too, so a dense MLX bonus can only appear where the rows show one
        vals = []
        for r in train:
            if r["_rt"] == "mlx" and r["_group"] == "dense" and r["context_tokens"] <= SHORT_CONTEXT:
                t0, read1, cost, _ = parts(r)
                if t0 + cost > 0:
                    vals.append((r["_meas_ms"] - read1) / (t0 + cost))
        sm["mlx"]["overhead_factor"]["dense"] = fitted(vals, 1.0, CLAMP_MLX)
        # 4b. small mixtures on MLX: the expert-layer rule (the group factors above stay as the fallback for a model
        #     without a layer count)
        sm["mlx"]["expert_layer"] = fit_expert_layer(train, sm)
        # 5. MLX attention cost per 32K, per chip generation: MLX rows past the short context. The M5 GPU generation
        #    pays a different long-context cost than M1 to M4 (the oMLX M5 Max ladders), so each group is fitted on
        #    its own rows; a group with too few rows takes the pre-M5 value and says so. Sparse-attention rows read
        #    their budget, not the context, and fit the index term below instead.
        for ctx_group in MLX_CONTEXT_GROUPS:
            vals = []
            for r in train:
                if r["_rt"] == "mlx" and r["context_tokens"] > SHORT_CONTEXT and r["_mlx_ctx"] == ctx_group and r["_budget"] is None:
                    t0, read1, cost, units = parts(r)
                    expert = mlx_expert_ms(sm, r["chip"], r["_moe_layers"], r["_model_type"]) if r["_group"] in EXPERT_LAYER_GROUPS else None
                    fixed = expert if expert is not None else (t0 + cost) * sm["mlx"]["overhead_factor"][r["_group"]]["value"]
                    attn = sm["attention_ms_per_32k"][r["_attn"] if r["_attn"] in sm["attention_ms_per_32k"] else "gqa"]["value"] * units
                    vals.append(max(0.0, (r["_meas_ms"] - read1 - fixed - attn) / units))
            sm["mlx"]["attention_ms_per_32k"][ctx_group] = fitted(vals, PROVISIONAL_MLX_ATTN, nd=1)
        if sm["mlx"]["attention_ms_per_32k"]["m5plus"]["source"] == "assumed":
            pre = sm["mlx"]["attention_ms_per_32k"]["pre_m5"]
            sm["mlx"]["attention_ms_per_32k"]["m5plus"] = {"value": pre["value"], "n": 0, "source": "assumed", "note": "no M5-generation MLX row past 8K yet; the pre-M5 value applies"}
        # 6. a sparse-attention model's index pass per 32K of the whole context on MLX, per chip generation: its MLX
        #    rows past the short context, after the read (over the budget), the fixed cost and the attention over the
        #    budget. A group with no rows takes the other's value scaled by the two groups' attention costs, assumed.
        index = sm["mlx"]["index_ms_per_32k"]
        attn_mlx = sm["mlx"]["attention_ms_per_32k"]
        for ctx_group in MLX_CONTEXT_GROUPS:
            vals = []
            for r in train:
                if r["_rt"] == "mlx" and r["context_tokens"] > SHORT_CONTEXT and r["_mlx_ctx"] == ctx_group and r["_budget"] is not None and not sparse_own_key(r["_model_type"]):
                    t0, read1, cost, units = parts(r)
                    expert = mlx_expert_ms(sm, r["chip"], r["_moe_layers"], r["_model_type"]) if r["_group"] in EXPERT_LAYER_GROUPS else None
                    fixed = expert if expert is not None else (t0 + cost) * sm["mlx"]["overhead_factor"][r["_group"]]["value"]
                    attended = attended_tokens(r["context_tokens"], "mlx", r["_budget"]) / 32768
                    attn = (sm["attention_ms_per_32k"][r["_attn"] if r["_attn"] in sm["attention_ms_per_32k"] else "gqa"]["value"] + attn_mlx[ctx_group]["value"]) * attended
                    vals.append(max(0.0, (r["_meas_ms"] - read1 - fixed - attn) / units))
            index[ctx_group] = fitted(vals, PROVISIONAL_MLX_INDEX)
        for ctx_group, other in (("pre_m5", "m5plus"), ("m5plus", "pre_m5")):
            if index[ctx_group]["source"] == "assumed" and index[other]["source"] == "fitted":
                scale = attn_mlx[ctx_group]["value"] / attn_mlx[other]["value"] if attn_mlx[other]["value"] > 0 else 1.0
                index[ctx_group] = {"value": round(index[other]["value"] * scale, 2), "n": 0, "source": "assumed",
                                    "note": f"no sparse-attention MLX row past 8K on this generation; the {other} value × {scale:.2f}, the ratio of the two generations' MLX attention costs"}
        # 7. sparse-attention architectures with terms of their own (0.21): the SSD table read, the step past the index
        #    budget and the growth per 32K, by chip generation
        own_terms = fit_sparse_own(train, sm)
        if own_terms:
            sm["mlx"]["sparse_by_architecture"] = own_terms

    # ---- evaluation ---------------------------------------------------------------------------------------------
    evaluated = []
    for r in rows:
        pred_ms = decode_row(r, sm)
        pred = 1000.0 / pred_ms
        old = None
        if legacy:
            eff = legacy_efficiency(r["chip"], legacy)
            old = legacy_tok_s(eff, r["bandwidth_gbs"], r["_gb"], r["_rt"], r["_is_moe"], r["active_params_b"], r["context_tokens"], legacy["runtime"])
        e_new, e_old = log_err(pred, r["tg"]), log_err(old, r["tg"])
        evaluated.append({"id": r["id"], "split": r["split"], "grade": r["grade"], "chip": r["chip"], "model": r["model"], "quant": r["quant_label"],
                          "runtime": r["runtime"], "context": r["context_tokens"], "class": r["_cls"], "group": r["_group"] if r["_rt"] == "mlx" else None,
                          "measured": r["tg"], "floor": round(pred, 1), "multiplier": round(old, 1) if old else None,
                          "err_floor": round(e_new, 3) if e_new is not None else None, "err_multiplier": round(e_old, 3) if e_old is not None else None,
                          "profile_source": r["_profile_source"]})
    def summary(rs: list[dict], key: str) -> dict:
        es = [x[key] for x in rs if x[key] is not None]
        if not es:
            return {"n": 0}
        es_sorted = sorted(es)
        p90 = es_sorted[min(len(es) - 1, int(math.ceil(0.9 * len(es))) - 1)]
        return {"n": len(es), "median": round(statistics.median(es), 3), "p90": round(p90, 3),
                "median_factor": round(math.exp(statistics.median(es)), 3), "p90_factor": round(math.exp(p90), 3)}
    ab = [x for x in evaluated if x["grade"] in ("A", "B")]
    holdout = [x for x in ab if x["split"] == "holdout"]
    train_e = [x for x in ab if x["split"] == "train"]
    worse = [x for x in ab if x["split"] in ("train", "holdout") and x["err_floor"] is not None and x["err_multiplier"] is not None
             and x["err_floor"] - x["err_multiplier"] > GATE_NO_WORSE]
    s_hold, s_train = summary(holdout, "err_floor"), summary(train_e, "err_floor")
    gate = {"holdout_median_max": round(GATE_HOLDOUT_MEDIAN, 3), "no_worse_than_multiplier_by": round(GATE_NO_WORSE, 3),
            "holdout_median": s_hold.get("median"), "rows_worse": [x["id"] for x in worse],
            "passed": bool(s_hold.get("n", 0) >= 12 and s_hold.get("median", 9) <= GATE_HOLDOUT_MEDIAN and not worse)}
    by_class = {c: summary([x for x in ab if x["class"] == c], "err_floor") for c in ARCH_CLASSES}
    by_runtime = {rt: summary([x for x in ab if x["runtime"] == rt], "err_floor") for rt in sorted({x["runtime"] for x in ab})}
    by_contrib = {}
    for c in sorted({r["contributor"] for r in rows}):
        by_contrib[c] = summary([x for x in ab if next(r for r in rows if r["id"] == x["id"])["contributor"] == c], "err_floor")
    validation_block = {
        "holdout_rule": validation.get("holdout_rule"), "n_train": s_train.get("n", 0), "n_holdout": s_hold.get("n", 0),
        "train_median_err": s_train.get("median"), "train_p90_err": s_train.get("p90"),
        "holdout_median_err": s_hold.get("median"), "holdout_p90_err": s_hold.get("p90"),
        "multiplier_holdout_median_err": summary(holdout, "err_multiplier").get("median"),
        "multiplier_train_median_err": summary(train_e, "err_multiplier").get("median"),
        "gate": gate, "fitted_at": validation.get("data_as_of"),
    }
    sm_out = {**sm, "validation": validation_block}
    report = {"rows": evaluated, "by_class": by_class, "by_runtime": by_runtime, "by_contributor": by_contrib,
              "train": s_train, "holdout": s_hold, "train_multiplier": summary(train_e, "err_multiplier"), "holdout_multiplier": summary(holdout, "err_multiplier"), "gate": gate}
    return sm_out, report


def legacy_efficiency(chip: str, legacy: dict) -> float | None:
    """The multiplier model's efficiency for a chip: by_chip → assumed → tier (speed.ts:resolveEfficiency)."""
    k = chip_key(chip)
    e = legacy["efficiency"]
    if k in e["by_chip"]:
        return e["by_chip"][k]["value"]
    if k in e["assumed"]:
        return e["assumed"][k]["value"]
    t = e["by_tier"].get(tier_of(k))
    return t["value"] if t else None


# ---- memory rows: informational residuals of the policy margins ---------------------------------------------------
def memory_residuals(validation: dict, policy: dict) -> list[dict]:
    out = []
    for r in validation["rows"]:
        if r.get("kind") != "memory" or r.get("split") == "report":
            continue
        a = r["arch"]
        weights = r.get("weights_gb")
        if weights is None:
            weights = r["active_params_b"] * r["bits"] / 8 if (a.get("experts_total") or 0) <= 1 else None
        if weights is None:
            continue
        mlx = r["runtime"] in ("mlx", "ollama-mlx")
        # the n-gram table of an MLX file stays on the SSD, as the engine counts it (memory.ts:neededMemory)
        table = 0.0 if r.get("table_in_memory") else table_on_ssd_gb(weights, "mlx" if mlx else "gguf", a)
        weights -= table
        cache = a["kv_bytes_per_token_8bit"] * (r.get("kv_bits", 16) / 8) * r["context_tokens"] / 1e9
        buffers = max(policy["bufferMinGb"], policy.get("bufferBaseGb", 0.0) + policy["bufferPct"] * weights)
        if policy.get("bufferCapGb"):
            buffers = min(policy["bufferCapGb"], buffers)
        # the prompt scratch is charged at the chip's rate: before the M5, or the M5 and later (memory.ts:scratchGb)
        rate = policy.get("mlxScratchGbPer1kM5", policy["mlxScratchGbPer1k"]) if mlx_context_group(r.get("chip", "")) == "m5plus" else policy["mlxScratchGbPer1k"]
        scratch = rate * max(0, r["context_tokens"] - policy["mlxScratchFromTokens"]) / 1024 if mlx else 0.0
        pred = weights + cache + buffers + scratch
        out.append({"id": r["id"], "split": r["split"], "context": r["context_tokens"], "measured_gb": r["peak_gb"], "predicted_gb": round(pred, 1),
                    "delta_gb": round(pred - r["peak_gb"], 1), "ssd_gb": round(table, 1)})
    return out


# ---- report -----------------------------------------------------------------------------------------------------
def render_report(sm: dict, report: dict, profiles: dict, tiers: dict, bin_checks: list[dict]) -> str:
    L = []
    L.append("# Floor speed model: fit report\n")
    L.append("## Chip profiles (from benchmarks.json)\n")
    L.append("| chip | effective GB/s | share of spec | t0 ms | rows | max err |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for c, p in sorted(profiles.items()):
        L.append(f"| {c} | {p['b_eff_gbs']} | {p['b_eff_ratio']:.2f} | {p['t0_ms']} | {p['fit_n']} | {p['fit_max_err_pct']} % |")
    L.append("\nTier medians: " + ", ".join(f"{t}: {v['b_eff_ratio']:.2f} / {v['t0_ms']} ms ({v['n_chips']} chips)" for t, v in tiers.items()))
    if bin_checks:
        L.append("\nOther GPU bins (ratio transfers across bins when own ≈ profile): " + "; ".join(f"{b['chip']} @{b['bandwidth_gbs']:.0f}: own {b['own_ratio']:.2f}/{b['own_t0_ms']} ms vs profile {b['profile_ratio']:.2f}/{b['profile_t0_ms']} ms" for b in bin_checks))
    L.append("\n## Fitted terms\n")
    L.append("| term | value | n | source | range |")
    L.append("|---|---:|---:|---|---|")
    for k, v in sm["read_factor"].items():
        L.append(f"| read factor {k} | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in sm["architecture_cost_ms"].items():
        L.append(f"| architecture cost {k} (ms) | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in sm["attention_ms_per_32k"].items():
        L.append(f"| attention cost {k} (ms per 32K) | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in sm["mlx"]["overhead_factor"].items():
        L.append(f"| MLX fixed-cost factor {k} | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in sm["mlx"]["attention_ms_per_32k"].items():
        L.append(f"| MLX attention cost {k} (ms per 32K) | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    el = sm["mlx"].get("expert_layer") or {}
    for k, v in (el.get("ms_per_layer") or {}).items():
        L.append(f"| MLX small mixtures: ms per expert layer, {k} | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in (el.get("by_architecture") or {}).items():
        L.append(f"| MLX small mixtures: {k}'s ratio to its generation's rate | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for k, v in sm["mlx"]["index_ms_per_32k"].items():
        L.append(f"| MLX sparse-attention index {k} (ms per 32K) | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
    for arch, t in (sm["mlx"].get("sparse_by_architecture") or {}).items():
        v = t["ssd_table_ms"]
        L.append(f"| {arch}: n-gram table read from the SSD (ms per word) | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")
        for name, label in (("step_ms", "step past the index budget (ms)"), ("index_ms_per_32k", "index cost (ms per 32K)")):
            for g, v in t[name].items():
                L.append(f"| {arch}: {label}, {g} | {v['value']} | {v.get('n', '')} | {v['source']} | {v.get('range', '')} |")

    g = report["gate"]
    L.append("\n## Errors (|ln(predicted ÷ measured)|, shown as a factor)\n")
    for name, s, m in (("train", report["train"], report["train_multiplier"]), ("holdout", report["holdout"], report["holdout_multiplier"])):
        L.append(f"- **{name}** ({s.get('n', 0)} rows): floor median ×{s.get('median_factor', '-')} (p90 ×{s.get('p90_factor', '-')}); multiplier median ×{m.get('median_factor', '-')} (p90 ×{m.get('p90_factor', '-')})")
    L.append(f"- **gate**: holdout median ≤ ×1.25 and no A/B row worse than the multiplier by more than ×1.30 → **{'PASSED' if g['passed'] else 'FAILED'}**" + (f"; rows worse: {', '.join(g['rows_worse'])}" if g["rows_worse"] else ""))
    L.append("\n| class | n | floor median | p90 |")
    L.append("|---|---:|---:|---:|")
    for c, s in report["by_class"].items():
        L.append(f"| {c} | {s.get('n', 0)} | ×{s.get('median_factor', '-')} | ×{s.get('p90_factor', '-')} |")
    L.append("\n| runtime | n | floor median | p90 |")
    L.append("|---|---:|---:|---:|")
    for c, s in report["by_runtime"].items():
        L.append(f"| {c} | {s.get('n', 0)} | ×{s.get('median_factor', '-')} | ×{s.get('p90_factor', '-')} |")
    L.append("\n| contributor | n | floor median | p90 |")
    L.append("|---|---:|---:|---:|")
    for c, s in report["by_contributor"].items():
        if s.get("n"):
            L.append(f"| {c} | {s['n']} | ×{s['median_factor']} | ×{s['p90_factor']} |")
    L.append("\n## Every row\n")
    L.append("| id | split | chip | model · quant · runtime | ctx | measured | floor | multiplier | class |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---|")
    for x in report["rows"]:
        L.append(f"| {x['id']} | {x['split']} | {x['chip']} | {x['model']} · {x['quant']} · {x['runtime']} | {x['context']} | {x['measured']} | {x['floor']} | {x['multiplier'] if x['multiplier'] is not None else '-'} | {x['class']}{(' / ' + x['group']) if x['group'] else ''} |")
    return "\n".join(L) + "\n"


def emit_cases(profiles: dict, assumed: dict, tiers: dict, sm: dict, validation: dict, path: str) -> None:
    """Parity fixtures for the TypeScript engine: inputs and the expected milliseconds to three decimals."""
    rows = prepare(validation["rows"], profiles, assumed, tiers)
    picks = ["llamacpp-15396-m4max-001", "spark-b7941-gpt-oss-120b-011", "zachrattner-m1ultra-qwen27b-q4km-032", "zachrattner-m1ultra-qwen27b-mlx4bit-036",
             "antek-m4max-qwen35-042", "fioravanti-m3ultra-qwen397-4bit-046", "mlx3209-m3ultra-qwen32b-058", "rentamac-m3ultra-kimi-gguf-097",
             "rentamac-m5max-dsv4-bench-093", "kizai-m3ultra-glm52-090", "hiesch-m3max-gemma26-071", "spark-b7941-qwen2.5-coder-7b-025",
             # the M5-generation MLX context cost: a 64K row on the M5 Max and the pre-M5 sweep row at the same depth
             "omlx-32bf9vtv-m5max-qwen27-079", "omlx-u79n8shx-m5max-nemotron-081",
             # 0.16: the n-gram-table class on both runtimes and the refitted small-mixture factor on the M5 Max
             "omlx-community-m5max-flashnext-139", "strata-mac-m5max-flashnext-llamacpp-148", "omlx-30onqu30-m5max-codernext-122", "omlx-r0jivd3q-m5max-gptoss120-132",
             # 0.17: the expert-layer rule on a base chip, a smaller GPU bin, the M5 generation at long context and a generation with too few rows of its own
             "omlx-h79f7jd8-m510-gptoss20-173", "omlx-1e4kajnv-m1ultra48-codernext-180", "omlx-30onqu30-m5max-codernext-126", "omlx-dko8sn9a-m612-gptoss20-178",
             # 0.17.3: sparse attention, the M5 index term at 128K and the pre-M5 one (assumed) on a short row
             "omlx-community-m5max-flashnext-155", "omlx-kciie4ga-m4max-flashnext-140",
             # 0.20: an architecture's own expert-layer ratio on the chip it was fitted on, and the generic rate on one it was not
             "omlx-rik07qtn-m5max40-qwen4-242", "omlx-9w81sw3l-m5pro16-qwen4-245",
             # 0.21: Qwen 4's own sparse terms: the SSD table and the step on the M5 Max, the M1's terms, and the M4 on the floor
             "aibridge-m5max128-qwen4-ssd-255", "omlx-qeuuhgsp-m1pro16-qwen4-263", "omlx-kkeb7esu-m410-qwen4-247"]
    cases = []
    for r in rows:
        if r["id"] not in picks:
            continue
        ms = decode_row(r, sm)
        cases.append({"id": r["id"], "chip": r["chip"], "moe_layers": r["_moe_layers"], "platform": r["_platform"], "bandwidth_gbs": r["bandwidth_gbs"], "profile": {"t0_ms": r["_profile"]["t0_ms"], "b_eff_ratio": r["_profile"]["b_eff_ratio"]},
                      "active_params_b": r["active_params_b"], "bits": r["bits"], "kv_bytes_per_token_8bit": r["arch"]["kv_bytes_per_token_8bit"], "kv_bits": r.get("kv_bits", 16),
                      "context_tokens": r["context_tokens"], "quant_label": r["quant_label"], "runtime": r["_rt"], "arch_class": r["_cls"], "mlx_group": r["_group"], "mlx_ctx": r["_mlx_ctx"],
                      "attention": r["_attn"], "sparse_budget": r["_budget"], "model_type": r["_model_type"], "table_on_ssd": r["_table_ssd"],
                      "gb_per_token": round(r["_gb"], 6), "expected_ms": round(ms, 3), "expected_tok_s": round(1000 / ms, 2)})
    with open(path, "w") as f:
        json.dump({"schema": "llm-sizer/speed-cases v1 — parity fixtures emitted by fit_speed.py --emit-cases; the engine's speed-parity test must reproduce expected_ms", "cases": cases}, f, indent=1)
    log(f"wrote {len(cases)} parity cases to {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--emit-cases", metavar="PATH")
    args = ap.parse_args()
    bench = json.loads((PUBLIC_DATA_DIR / "benchmarks.json").read_text())
    validation = json.loads((PUBLIC_DATA_DIR / "validation.json").read_text())
    machines = json.loads((PUBLIC_DATA_DIR / "machines.json").read_text())["machines"]
    legacy = json.loads((PUBLIC_DATA_DIR / "factors.json").read_text()) if (PUBLIC_DATA_DIR / "factors.json").exists() else None
    profiles, bin_checks = fit_floor_profiles(bench["rows"], spec_bandwidth(machines))
    tiers = tier_profiles(profiles)
    assumed = assumed_profiles(tiers)
    sm, report = fit_speed_model(profiles, assumed, tiers, validation, legacy)
    if args.report or not (args.memory or args.emit_cases):
        print(render_report(sm, report, profiles, tiers, bin_checks))
    if args.memory:
        from calibrate import MEMORY_POLICY
        for row in memory_residuals(validation, MEMORY_POLICY):
            print(row)
    if args.emit_cases:
        emit_cases(profiles, assumed, tiers, sm, validation, args.emit_cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
