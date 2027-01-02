# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Local research registry. Keep input files and return matrices outside the journal."""

import hashlib
import re
from pathlib import Path
from typing import Literal

from backtester.research.audit import _configuration, append_record, fingerprint
from backtester.version import __version__


def record_experiment(
    ledger: Path,
    *,
    run_id: str,
    strategy: str,
    family: str,
    configuration: object,
    inputs: dict[str, str],
    source_sha256: str,
    outcome: Literal["completed", "failed", "rejected", "inconclusive"],
    artifacts: dict[str, Path],
    trials: dict[str, str],
) -> str:
    """Store identifiers, outcomes and hashes. Supply opaque labels, never personal data."""
    if outcome not in {"completed", "failed", "rejected", "inconclusive"}:
        raise ValueError("Invalid outcome")
    if not inputs or (outcome == "completed" and (not artifacts or not trials)):
        raise ValueError("Missing experiment evidence")
    for label in (strategy, family, *inputs, *artifacts, *trials):
        if not re.fullmatch(r"[A-Za-z0-9_.+-]{1,128}", label):
            raise ValueError("Invalid identifier")
    if any(
        v not in {"completed", "failed", "rejected", "inconclusive", "selected"}
        for v in trials.values()
    ):
        raise ValueError("Invalid trial status")
    if any(not re.fullmatch("[a-f0-9]{64}", v) for v in [source_sha256, *inputs.values()]):
        raise ValueError("Expected SHA-256 fingerprints")
    configuration = _configuration(configuration)
    return append_record(
        ledger,
        run_id,
        dict(
            strategy=strategy,
            family=family,
            engine=__version__,
            source_sha256=source_sha256,
            configuration=configuration,
            configuration_sha256=fingerprint(configuration),
            inputs=inputs,
            outcome=outcome,
            trials=trials,
            artifacts={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in artifacts.items()},
        ),
    )
