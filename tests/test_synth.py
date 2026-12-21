import json

from lethe.synth import (
    SyntheticDatasetConfig,
    evaluate_cascade_baseline,
    generate_dataset,
    generate_user,
    load_dataset,
    save_dataset,
)


def test_generate_user_is_deterministic():
    u1 = generate_user("u0001", seed=99, lineage_drop_rate=0.5)
    u2 = generate_user("u0001", seed=99, lineage_drop_rate=0.5)
    assert u1 == u2


def test_dataset_roundtrip_jsonl(tmp_path):
    cfg = SyntheticDatasetConfig(n_users=5, seed=7, lineage_drop_rate=0.5)
    users = generate_dataset(cfg)
    out = save_dataset(users, tmp_path / "synth_v0", config=cfg)

    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["n_users"] == 5
    assert metadata["version"] == "0.1.0"

    loaded = load_dataset(out)
    assert loaded == users


def test_cascade_baseline_reports_nonzero_residue_and_preserves_benign():
    cfg = SyntheticDatasetConfig(n_users=25, seed=42, lineage_drop_rate=0.5)
    users = generate_dataset(cfg)
    report = evaluate_cascade_baseline(users)

    assert report.total_requests == 25 * cfg.facts_per_user
    assert report.requests_with_residue > 0
    assert report.total_residue_items > 0
    assert report.residue_without_literal_secret > 0
    assert report.benign_items_deleted == 0
    assert 0.3 < report.empirical_drop_rate < 0.7


def test_zero_drop_rate_has_zero_residue():
    cfg = SyntheticDatasetConfig(n_users=10, seed=42, lineage_drop_rate=0.0)
    users = generate_dataset(cfg)
    report = evaluate_cascade_baseline(users)

    assert report.requests_with_residue == 0
    assert report.total_residue_items == 0
    assert report.benign_items_deleted == 0
