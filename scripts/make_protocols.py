"""Split a cropped test manifest into paired protocols with a shared bona fide set.

The source (e.g. celeba_spoof) and its protocols are defined in configs/protocols.yaml.
Each protocol is written to <manifests_root>/protocols/<name>.csv with all bona fide rows
of the source plus the rows of its attack groups. Rows with a failed crop are kept (the
`status` column tells them apart), so every protocol of a pair drops the same bona fide
rows at evaluation time.

Usage:
    python scripts/make_protocols.py --source celeba_spoof
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml
from spoofshift.manifests import counts_table
from spoofshift.protocols import paired_protocols


def main() -> None:
    """Write the protocol manifests of one source and print their usable counts."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", required=True, help="key in configs/protocols.yaml")
    ap.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "protocols.yaml"
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)[args.source]

    df = pd.read_csv(paths["manifests_root"] / cfg["manifest"])
    out_dir = paths["manifests_root"] / "protocols"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pdf in paired_protocols(df, cfg["protocols"]).items():
        pdf.to_csv(out_dir / f"{name}.csv", index=False)
        ok = pdf[pdf["status"] == "ok"]
        print(f"\n{name}: {out_dir / f'{name}.csv'}")
        print(counts_table(ok, ["group"]).to_string(index=False))


if __name__ == "__main__":
    main()
