"""Evaluation of saved models on the test protocols and the two-factor effects.

Models are trained once; evaluation notebooks load them, check that the frozen threshold is
the one logged on validation, score only the protocols that are not yet in
``results/runs.csv`` for that model and seed, and then summarise ACER into the effects of
the two-factor design:

* attack effect  = E(P1) - E(P0),
* domain effect  = E(P2) - E(P0),
* interaction    = E(P3) - E(P1) - E(P2) + E(P0).

Extra target-domain protocols (``P2_<dataset>``, ``P3_<dataset>``) give further domain
effects against P0 and, where a dataset has both, a target-domain attack effect.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

VAL_PROTOCOL = "val_celeba"
MAIN_PROTOCOLS = ("P0", "P1", "P2", "P3")


def read_runs(path: Path) -> pd.DataFrame:
    """Read the run log; an empty frame when it does not exist yet."""
    if not Path(path).is_file():
        return pd.DataFrame(columns=["model", "seed", "protocol", "threshold", "acer"])
    return pd.read_csv(path)


def pending_protocols(
    runs: pd.DataFrame, model: str, seeds: Iterable[int], protocols: Iterable[str]
) -> list[tuple[int, str]]:
    """(seed, protocol) pairs of a model that are not logged yet.

    Args:
        runs: The run log.
        model: Model name as logged.
        seeds: Seeds of the model.
        protocols: Protocol names to evaluate.

    Returns:
        Missing pairs, ordered by seed and then by the order of ``protocols``.
    """
    mine = runs[runs["model"] == model]
    done = set(zip(mine["seed"].astype(int), mine["protocol"]))
    protocols = list(protocols)
    return [(s, p) for s in seeds for p in protocols if (int(s), p) not in done]


def check_threshold(
    runs: pd.DataFrame, model: str, seed: int, threshold: float, tol: float = 1e-9
) -> None:
    """Check that a saved model's threshold is the one logged on validation.

    Args:
        runs: The run log.
        model: Model name as logged.
        seed: Training seed.
        threshold: Threshold stored with the saved model.
        tol: Allowed absolute difference (CSV round trip).

    Raises:
        ValueError: If the validation row is missing, duplicated or has another threshold.
    """
    rows = runs[
        (runs["model"] == model)
        & (runs["seed"].astype(int) == seed)
        & (runs["protocol"] == VAL_PROTOCOL)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"{model} seed {seed}: {len(rows)} {VAL_PROTOCOL} rows, need 1"
        )
    logged = float(rows["threshold"].iloc[0])
    if abs(logged - threshold) > tol:
        raise ValueError(
            f"{model} seed {seed}: saved threshold {threshold} != logged {logged}"
        )


def two_factor_effects(acer: Mapping[str, float]) -> dict[str, float]:
    """Attack, domain and interaction effects from the ACER of P0-P3.

    Args:
        acer: ACER by protocol name; must contain P0, P1, P2 and P3.

    Returns:
        ``attack``, ``domain`` and ``interaction``.

    Raises:
        KeyError: If one of the main protocols is missing.
    """
    e0, e1, e2, e3 = (acer[p] for p in MAIN_PROTOCOLS)
    return {
        "attack": e1 - e0,
        "domain": e2 - e0,
        "interaction": e3 - e1 - e2 + e0,
    }


def extra_effects(acer: Mapping[str, float]) -> pd.DataFrame:
    """Effects of the extra target domains ``P2_<dataset>`` / ``P3_<dataset>``.

    Args:
        acer: ACER by protocol name; must contain P0 and P1.

    Returns:
        One row per extra dataset with ``domain_seen = E(P2_x) - E(P0)``,
        ``domain_unseen = E(P3_x) - E(P1)`` and ``attack_target = E(P3_x) - E(P2_x)``,
        NaN where the dataset lacks one of the protocols.
    """
    acer = dict(acer)
    datasets = sorted(
        {p.split("_", 1)[1] for p in acer if p[:3] in ("P2_", "P3_") and "_" in p}
    )
    rows = []
    for d in datasets:
        p2, p3 = acer.get(f"P2_{d}"), acer.get(f"P3_{d}")
        nan = float("nan")
        rows.append(
            {
                "dataset": d,
                "domain_seen": p2 - acer["P0"] if p2 is not None else nan,
                "domain_unseen": p3 - acer["P1"] if p3 is not None else nan,
                "attack_target": p3 - p2 if p2 is not None and p3 is not None else nan,
            }
        )
    return pd.DataFrame(
        rows, columns=["dataset", "domain_seen", "domain_unseen", "attack_target"]
    )
