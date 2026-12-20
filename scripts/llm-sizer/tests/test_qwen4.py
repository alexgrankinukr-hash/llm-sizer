"""Qwen 4 35B-A3B (qwen4_moe, METHODOLOGY §5 and §6.1): its n-gram table, its sparse attention, its own expert-layer
ratio and (0.21) its own sparse terms, mirrored from the engine and fitted on its own rows without moving anything else."""
import json
import re
from pathlib import Path

import pytest

from arch import KNOWN_MODEL_TYPES
from common import PUBLIC_DATA_DIR
from fit_speed import assumed_profiles, fit_floor_profiles, fit_speed_model, spec_bandwidth, tier_profiles
from speed_model import (EXPERT_LAYER_OWN_RATIO, SPARSE_OWN_TERMS, decode_ms, expert_ratio, expert_ratio_key, generation_term, mlx_expert_ms, sparse_budget,
                         sparse_own_key, table_on_ssd_gb)

CONSTANTS_TS = Path(__file__).resolve().parents[3] / "src" / "lib" / "llm-sizer" / "engine" / "constants.ts"
QWEN4 = {"attention": "gqa", "experts_total": 256, "linear_layers": 30, "kv_bytes_per_token_8bit": 10240, "layers": 40, "moe_layers": 40, "model_type": "qwen4_moe_text"}


def _fit():
    bench = json.loads((PUBLIC_DATA_DIR / "benchmarks.json").read_text())
    validation = json.loads((PUBLIC_DATA_DIR / "validation.json").read_text())
    machines = json.loads((PUBLIC_DATA_DIR / "machines.json").read_text())["machines"]
    profiles, _ = fit_floor_profiles(bench["rows"], spec_bandwidth(machines))
    tiers = tier_profiles(profiles)
    assumed = assumed_profiles(tiers)
    sm, report = fit_speed_model(profiles, assumed, tiers, validation, None)
    return sm, report, validation, (profiles, assumed, tiers)


def test_the_import_knows_the_architecture():
    assert {"qwen4_moe", "qwen4_moe_text"} <= KNOWN_MODEL_TYPES


def test_the_own_ratio_list_is_the_engines():
    m = re.search(r"export const EXPERT_LAYER_OWN_RATIO[^=]*=\s*\[(.*?)\];", CONSTANTS_TS.read_text(), re.S)
    assert m, "EXPERT_LAYER_OWN_RATIO not found in constants.ts"
    assert tuple(re.findall(r"'([^']+)'", m.group(1))) == EXPERT_LAYER_OWN_RATIO


def test_the_sparse_terms_list_is_the_engines():
    m = re.search(r"export const SPARSE_OWN_TERMS[^=]*=\s*\[(.*?)\];", CONSTANTS_TS.read_text(), re.S)
    assert m, "SPARSE_OWN_TERMS not found in constants.ts"
    assert tuple(re.findall(r"'([^']+)'", m.group(1))) == SPARSE_OWN_TERMS
    assert sparse_own_key("qwen4_moe_text") == "qwen4_moe" and sparse_own_key("qwen4_exp_text") is None


def test_table_and_index():
    # 11.52 of the 32.15 GB mlx-community 4-bit file is the per-layer n-gram embedding
    assert table_on_ssd_gb(32.15, "mlx", QWEN4) == pytest.approx(11.51, abs=0.01)
    assert table_on_ssd_gb(32.04, "gguf", QWEN4) == 0.0
    assert sparse_budget(QWEN4) == 2048
    # the older architecture keeps its own entries: the prefixes do not overlap
    assert expert_ratio_key("qwen4_exp_text") is None
    assert expert_ratio_key("qwen4_moe_text") == "qwen4_moe"


def test_the_ratio_is_fitted_on_its_own_rows_and_applies_only_where_it_was_measured():
    sm, _, _, _ = _fit()
    el = sm["mlx"]["expert_layer"]
    entry = el["by_architecture"]["qwen4_moe"]
    # two oMLX board runs and the maintainer's own short run with the table in memory (0.21); the runs with the table on
    # the SSD or past the index budget fit the sparse terms instead
    assert entry["source"] == "fitted" and entry["n"] == 3 and entry["chips"] == ["M5 Max"]
    assert 0.35 <= entry["value"] <= 0.5
    # the M5 Ultra has a value of its own, assumed from a paired comparison, so it no longer writes below the M5 Max
    assert entry["by_chip"]["M5 Ultra"]["source"] == "assumed"
    assert expert_ratio(el, "M5 Ultra", "qwen4_moe_text") == entry["by_chip"]["M5 Ultra"]["value"] == 0.5
    # the generations' own rates and the fallback factor are fitted without Qwen 4's rows
    assert el["rows_by_generation"]["M5"] == 10
    assert sm["mlx"]["overhead_factor"]["small_active_moe_m4plus"]["n"] == 20
    assert expert_ratio(el, "M5 Max (32-core GPU)", "qwen4_moe_text") == entry["value"]
    assert expert_ratio(el, "M5 Pro", "qwen4_moe_text") == 1.0
    assert expert_ratio(el, "M5 Max", "qwen3_5_moe_text") == 1.0
    assert mlx_expert_ms(sm, "M5 Max", 40, "qwen4_moe_text") == pytest.approx(40 * el["ms_per_layer"]["M5"]["value"] * entry["value"])


def test_the_community_rows_land_where_the_methodology_says():
    sm, report, _, _ = _fit()
    rows = {r["id"]: r for r in report["rows"] if "qwen4" in r["id"]}
    # the board's two runs and the maintainer's seven, from a short prompt with the table in memory to 103K on the SSD
    m5max = [r for r in rows.values() if r["chip"] == "M5 Max"]
    assert len(m5max) == 9 and all(abs(r["floor"] / r["measured"] - 1) < 0.06 for r in m5max)
    # the 16-core M1 Pro session, 1K to 64K, trains the M1's terms
    m1pro = [r for r in rows.values() if r["chip"] == "M1 Pro"]
    assert len(m1pro) == 6 and all(abs(r["floor"] / r["measured"] - 1) < 0.05 for r in m1pro)
    # held out: the M5 Pro's oQ4e runs at 1K, 8K and 32K within 10 %; the 3-bit M4 run is the known miss (METHODOLOGY §8)
    for r in rows.values():
        if r["chip"] == "M5 Pro":
            assert r["split"] == "holdout" and 1.0 <= r["floor"] / r["measured"] < 1.1, r["id"]
    m4 = next(r for r in rows.values() if r["chip"] == "M4")
    assert m4["floor"] / m4["measured"] > 1.4


def test_the_config_reads_as_a_known_hybrid(configs):
    from arch import classify
    a = classify(configs["qwen4-35b-a3b"])
    assert a.model_type == "qwen4_moe_text" and not a.conventional_assumed
    assert (a.layers, a.kv_layers, a.linear_layers, a.moe_layers, a.experts_total) == (40, 10, 30, 40, 256)
    # 10 attention layers × 2 KV heads × 256 × 2 (keys and values) at 8 bits: 10,240 bytes, 20 KB a token at FP16
    assert a.full_bytes_per_token_8bit == 10240


def test_the_sparse_terms_are_fitted_per_generation_and_floor_the_others():
    sm, _, _, _ = _fit()
    t = sm["mlx"]["sparse_by_architecture"]["qwen4_moe"]
    # Alex's M5 Max: 169.5 in memory and 149.5 / 151.2 on the SSD on a short prompt
    assert t["ssd_table_ms"]["source"] == "fitted" and t["ssd_table_ms"]["n"] == 2 and 0.6 <= t["ssd_table_ms"]["value"] <= 0.9
    assert set(t["step_ms"]) == set(t["index_ms_per_32k"]) == {"M1", "M5"}
    assert 0.5 <= t["step_ms"]["M5"]["value"] <= 1.1 and 0.8 <= t["index_ms_per_32k"]["M5"]["value"] <= 1.2
    assert 1.2 <= t["step_ms"]["M1"]["value"] <= 1.7 and 2.5 <= t["index_ms_per_32k"]["M1"]["value"] <= 3.5
    # M2 to M4 have no long-context run: they take the smallest value (the M5's) as a floor, marked provisional
    for chip in ("M2 Max", "M3 Pro", "M4 Max", "M6"):
        assert generation_term(t["step_ms"], chip) == (t["step_ms"]["M5"]["value"], True), chip
        assert generation_term(t["index_ms_per_32k"], chip) == (t["index_ms_per_32k"]["M5"]["value"], True), chip
    assert generation_term(t["step_ms"], "M1 Ultra") == (t["step_ms"]["M1"]["value"], False)
    # a chip whose generation cannot be read takes the largest, the conservative value
    assert generation_term(t["index_ms_per_32k"], "Custom GPU") == (t["index_ms_per_32k"]["M1"]["value"], True)
    # the generic index term is still Flash Next's alone
    assert sm["mlx"]["index_ms_per_32k"]["m5plus"]["n"] == 3


def test_writing_falls_with_context_and_the_ultra_writes_above_the_max():
    sm, _, _, (profiles, assumed, _) = _fit()

    def tok_s(chip: str, profile: dict, bw: float, ctx: int, ssd: bool = True) -> float:
        gb = 3.0 * 4.53 / 8 + 10240 * 2 * min(ctx, 2048) / 1e9
        return 1000 / decode_ms(profile, bw, gb, "mlx", "moe_hybrid", "mlx", "small_active_moe_m4plus", "gqa", ctx, sm, "apple",
                                "m5plus" if chip.startswith("M5") else "pre_m5", chip, 40, 2048, "qwen4_moe_text", ssd)

    m5max = [tok_s("M5 Max", profiles["M5 Max"], 614, n) for n in (1024, 8192, 32768, 131072)]
    assert m5max == sorted(m5max, reverse=True) and m5max[1] < 0.9 * m5max[0]
    assert tok_s("M5 Max", profiles["M5 Max"], 614, 1024, ssd=False) > m5max[0]
    ultra = [tok_s("M5 Ultra", assumed["M5 Ultra"], 1200, n) for n in (8192, 32768, 131072)]
    assert all(u > m for u, m in zip(ultra, m5max[1:]))
