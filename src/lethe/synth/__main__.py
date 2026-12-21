"""CLI entrypoint: `python -m lethe.synth`."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from lethe.synth.generator import (
    SyntheticDatasetConfig,
    evaluate_cascade_baseline,
    generate_dataset,
    save_dataset,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Lethe synthetic lineage dataset v0 and report cascade residue."
    )
    parser.add_argument("--n-users", type=int, default=200)
    parser.add_argument("--facts-per-user", type=int, default=4)
    parser.add_argument("--benign-per-user", type=int, default=4)
    parser.add_argument("--drop-rate", type=float, default=0.5)
    parser.add_argument("--merged-summary-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/synth_v0")
    args = parser.parse_args(argv)

    config = SyntheticDatasetConfig(
        n_users=args.n_users,
        facts_per_user=args.facts_per_user,
        benign_per_user=args.benign_per_user,
        lineage_drop_rate=args.drop_rate,
        merged_summary_prob=args.merged_summary_prob,
        seed=args.seed,
    )
    users = generate_dataset(config)
    out_path = save_dataset(users, args.out, config=config)
    report = evaluate_cascade_baseline(users)

    summary = {
        "output_dir": str(out_path),
        "config": asdict(config),
        "cascade_baseline": asdict(report),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
