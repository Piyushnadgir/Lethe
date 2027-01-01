from lethe.eval import apply_deletion, evaluate_leakage_modes
from lethe.synth import SyntheticDatasetConfig, generate_dataset


def test_apply_deletion_modes_ignore_true_parents():
    cfg = SyntheticDatasetConfig(n_users=5, seed=42, lineage_drop_rate=0.5)
    user = generate_dataset(cfg)[0]
    target = user.forget_targets[0]

    s_none = user.build_store()
    assert apply_deletion(s_none, target.raw_item_id, "none") == set()

    s_rec = user.build_store()
    assert apply_deletion(s_rec, target.raw_item_id, "record_only") == {target.raw_item_id}

    s_cas = user.build_store()
    removed = apply_deletion(s_cas, target.raw_item_id, "cascade")
    assert target.raw_item_id in removed
    assert removed == {target.raw_item_id} | user.build_store().recorded_descendants(
        target.raw_item_id
    )


def test_week2_eval_shows_clear_leakage_gap_and_full_benign_retention():
    cfg = SyntheticDatasetConfig(n_users=25, seed=42, lineage_drop_rate=0.5)
    users = generate_dataset(cfg)
    report, spot = evaluate_leakage_modes(users, top_k=3, collect_spot_check=True)

    by_mode = {s.mode: s for s in report.summaries}
    assert set(by_mode.keys()) == {"none", "record_only", "cascade"}

    assert by_mode["none"].leakage_rate >= by_mode["record_only"].leakage_rate
    assert by_mode["record_only"].leakage_rate >= by_mode["cascade"].leakage_rate
    assert by_mode["cascade"].leakage_rate > 0.0
    assert by_mode["cascade"].non_literal_leak_probes > 0
    assert by_mode["cascade"].benign_retention == 1.0
    assert by_mode["cascade"].llm_calls == 0
    assert len(spot) > 0
