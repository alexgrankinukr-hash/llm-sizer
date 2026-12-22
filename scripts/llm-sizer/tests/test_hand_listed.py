"""Models the import cannot read alone (discover.py): a config.json from a published copy, and files named by hand."""
import json
from pathlib import Path

from discover import Discovery
from hf import RepoInfo

OVERRIDES = json.loads((Path(__file__).resolve().parents[1] / "models.overrides.json").read_text())
MAKER, COPY = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"


class FakeHf:
    token, calls, cache_hits = None, 0, 0

    def __init__(self, config):
        self._config, self.asked = config, []

    def repo_info(self, repo_id, sha=None):
        size = {MAKER: 63_290_000_000, COPY: 58_436_220_163}[repo_id]
        return RepoInfo(id=repo_id, sha="s", last_modified=None, created_at=None, downloads=1, pipeline_tag="image-text-to-text", base_models=[],
                        safetensors_total=None, gated=False, tags=["license:other"], siblings=[{"rfilename": "model.safetensors", "size": size}])

    def config(self, repo_id, sha):
        self.asked.append(repo_id)
        return self._config, None

    def search(self, *a, **k):
        return []


def test_mistral_5_nano_is_read_from_the_copy_and_keeps_its_mlx_file(configs):
    hf = FakeHf(configs["nemochonk-nano-95b-a7b-preview"])
    d = Discovery(hf, None, OVERRIDES, dry_run=True)
    seen, written = [], []
    d.upsert_quants = lambda model_id, repo, quants, quantizer, total: seen.append((model_id, repo, quantizer, [(q.format, q.label, q.bits) for q in quants]))
    d.exec = lambda sql, params=(): written.append((sql, params))
    from discover import BaseWork
    featured = next(f for f in OVERRIDES["featured"] if f["hf_repo"] == MAKER)
    d.process_base(BaseWork(MAKER, "mistralai", "NemoChonk-Nano-95B-A7B-Preview", featured), "only")
    assert hf.asked == [COPY]
    # the maker's own file is labelled with the maker's precision, not the copy's; the hand-named MLX file is a 4-bit build
    assert seen == [(featured["id"], MAKER, "official", [("safetensors", "FP4", 5.32)]),
                    (featured["id"], COPY, "mlx-community", [("mlx", "MLX-MXFP4", 4.91)])]
    model = next(p for s, p in written if "INTO llm_sizer.models " in s)
    assert model[6:9] == (95_200_000_000, 6_700_000_000, "override")


def test_hand_listed_files_have_the_fields_the_import_reads():
    for model_id, ov in OVERRIDES["models"].items():
        for b in ov.get("builds", []):
            assert set(b) == {"repo", "format", "label"} and b["format"] in ("gguf", "mlx"), model_id


def test_no_model_is_both_on_the_top_list_and_in_always_import():
    featured = [f["hf_repo"] for f in OVERRIDES["featured"]]
    assert len(set(featured)) == len(featured) and not set(featured) & set(OVERRIDES["always_import"])
    assert [f["rank"] for f in OVERRIDES["featured"]] == list(range(1, len(featured) + 1))
