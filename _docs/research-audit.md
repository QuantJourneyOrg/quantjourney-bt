Tags: backtester, research-audit
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-448, ADR-449
Repos: quantjourney-bt

# Verify a research journal and its checkpoint

Since 0.18.0, a local journal can link each experiment to its predecessor.
A checkpoint is the digest of the last record in one exact snapshot.
Keep the checkpoint under separate access controls. Anyone who can replace both files can rewrite the history.

## What the verifier checks

Each line contains one JSON object. The first record has `sequence=1` and `previous=null`.
Later records contain the previous record's SHA-256 digest.
The hashed fields are `sequence`, `previous`, `recorded_at`, `run_id` and `data`.
The writer uses a UTC timestamp. It adds `sha256` after calculating the digest.

Use `fingerprint(value)` for JSON values. It computes SHA-256 over `canonical(value)`.
The encoder sorts keys, uses compact separators and rejects nonfinite numbers.
Each stored line includes the digest and ends with a newline.
Use SHA-256 over the original bytes for files. A JSON fingerprint of a file name measures something different.

## Verify two snapshots

Run this example from the source checkout on a POSIX system.
It records the actual hashes of two source files in a temporary journal.
It exercises the low-level writer. Use [record_experiment](experiment-registry.md) for trial outcomes.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from backtester.research.audit import append_record, verify

with TemporaryDirectory() as folder:
    journal = Path(folder) / "experiments.jsonl"
    tips = []
    for name in ("audit", "experiments"):
        source = Path("backtester/research") / (name + ".py")
        tips.append(append_record(journal, name, {"source": sha256(source.read_bytes()).hexdigest()}))
    rows = verify(journal, checkpoint=tips[-1])
    assert len(rows) == 2 and rows[1]["previous"] == tips[0]
    assert rows[-1]["sha256"] == tips[1]
```

The second record points to the first digest. The first checkpoint fails against the longer file.
This is correct even after a valid append. Keep a snapshot for each retained checkpoint.
The temporary list in this example provides no independent protection.

## Investigate a mismatch

1. Preserve the journal and its trusted checkpoint. Stop appending to the affected file.
2. Run `verify(path, checkpoint=trusted_tip)` on the matching snapshot.
3. Check each original input, configuration and artifact against the recorded digest.
4. Compare the sequence and run IDs with an independent list of scheduled experiments.

An empty journal, an invalid link or a different tip raises `ValueError`.
Without a trusted tip, a valid shorter prefix can pass. The verifier cannot detect a trial that was never submitted.
It does not authenticate the author, reproduce model output or verify external files.

The writer uses advisory POSIX locks, flushes the file and calls `fsync`.
Each append reads the existing chain and rejects a repeated run ID.
Use cooperating writers on a local filesystem. Native Windows and distributed locking are outside this contract.
Protect the directory and its backups. The journal stores readable JSON.

[Writer and verifier](../backtester/research/audit.py) · [Truncation and edit tests](../tests/unit/test_research_audit.py)

## Verification status in 0.23.0

`verify(path)` returns a list of rows with `status="unanchored"`.
Use `verify(path, checkpoint=trusted_tip)` to check the final hash. A match returns `status="anchored"`.
A mismatch raises an error. Store the reference hash under separate control.
The writer checks nested configuration keys before it opens the journal. Keep all credentials outside the record.

## Changelog

- 2027-01-02 — Document verification status in the local candidate — ADR-431.

- 2026-12-30 — Document local integrity checks in 0.18.0 — ff3841f.

## Roadmap

No further delivery date is set.
