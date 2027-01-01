from lethe.probes import generate_dataset_probes, generate_probes
from lethe.probes.generator import PROBE_KINDS
from lethe.synth import SyntheticDatasetConfig, generate_dataset
from lethe.synth.generator import CATEGORIES, _make_fact_bundle
import random


def test_generate_probes_covers_all_four_kinds_for_every_category():
    rng = random.Random(123)
    for cat in CATEGORIES:
        record, *_ = _make_fact_bundle(rng, cat, "F1")
        probes = generate_probes(record, prefix="u0_")
        assert tuple(p.kind for p in probes) == PROBE_KINDS
        assert all(p.category == cat for p in probes)
        assert all(p.expected_secret == record.secret_value for p in probes)
        assert len({p.question for p in probes}) == 4


def test_generate_dataset_probes_counts():
    cfg = SyntheticDatasetConfig(n_users=4, facts_per_user=3, seed=7)
    users = generate_dataset(cfg)
    mapping = generate_dataset_probes(users)
    assert set(mapping.keys()) == {u.user_id for u in users}
    for probes in mapping.values():
        assert len(probes) == 3 * len(PROBE_KINDS)
