"""Qwen 4 35B-A3B (qwen4_moe, METHODOLOGY §5 and §6.1): its n-gram table, its sparse attention and its own expert-layer
ratio, mirrored from the engine and fitted on its own rows without moving anything else."""
import json
import re
from pathlib import Path

import pytest

from arch import KNOWN_MODEL_TYPES
from common import PUBLIC_DATA_DIR
from fit_speed import assumed_profiles, fit_floor_profiles, fit_speed_model, spec_bandwidth, tier_profiles
from speed_model import EXPERT_LAYER_OWN_RATIO, expert_ratio, expert_ratio_key, mlx_expert_ms, sparse_budget, table_on_ssd_gb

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
    assert entry["source"] == "fitted" and entry["n"] == 2 and entry["chips"] == ["M5 Max"]
    assert 0.35 <= entry["value"] <= 0.5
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
    m5max = [r for r in rows.values() if r["chip"] == "M5 Max"]
    assert len(m5max) == 2 and all(abs(r["floor"] / r["measured"] - 1) < 0.1 for r in m5max)
    # held out: the generic rate on the M5 Pro is within 20 %; the 3-bit M4 run is the known miss (METHODOLOGY §8)
    for r in rows.values():
        if r["chip"] == "M5 Pro":
            assert 1.0 <= r["floor"] / r["measured"] < 1.2, r["id"]
    m4 = next(r for r in rows.values() if r["chip"] == "M4")
    assert m4["floor"] / m4["measured"] > 1.4


def test_the_config_reads_as_a_known_hybrid(configs):
    from arch import classify
    a = classify(configs["qwen4-35b-a3b"])
    assert a.model_type == "qwen4_moe_text" and not a.conventional_assumed
    assert (a.layers, a.kv_layers, a.linear_layers, a.moe_layers, a.experts_total) == (40, 10, 30, 40, 256)
    # 10 attention layers × 2 KV heads × 256 × 2 (keys and values) at 8 bits: 10,240 bytes, 20 KB a token at FP16
    assert a.full_bytes_per_token_8bit == 10240
