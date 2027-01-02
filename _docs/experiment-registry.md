Tags: backtester, experiment-registry
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-448, ADR-449
Repos: quantjourney-bt

# Record a research experiment

From 0.18.0, `record_experiment` appends one run to a local POSIX journal.
Use it after each decision, including failures and rejections. A journal of winners alone cannot describe the search.
The caller supplies the trial family and outcomes. The function does not discover trials or calculate catalogue-wide selection risk.

## Prepare the evidence

| Argument | Contract |
|---|---|
| `ledger` | Local `Path`. Create its parent directory first. |
| `run_id` | Unique opaque identifier, 1–128 ASCII letters, digits, periods, underscores or hyphens |
| `strategy`, `family` | Stable labels for the rule and its comparison group |
| `configuration` | JSON-compatible settings. Retain the original object separately. |
| `inputs`, `source_sha256` | Nonempty input label to digest map and a source digest. Use 64 lowercase hexadecimal characters per digest. |
| `outcome` | `completed`, `failed`, `rejected` or `inconclusive` |
| `trials` | Trial label to status. Trial status also accepts `selected`. |
| `artifacts` | Artifact label to file path. The function hashes each file at registration. |

Labels use the run ID alphabet and also allow a plus sign. Keep identifiers free of personal information and secrets.
A completed run needs at least one artifact and one trial. Every outcome needs input evidence.
The engine records its version and the configuration digest. It checks the syntax of supplied source and input hashes.
You must calculate these on the exact bytes you used.

## Register a completed diagnostic

Run from the repository root on a POSIX system. This example calculates returns from a bundled test fixture.
It verifies the file before the temporary directory closes. It makes no claim about market performance.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from backtester.research.audit import fingerprint, verify
from backtester.research.experiments import record_experiment

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

source = Path("_docs/experiment-registry.md")
prices = Path("tests/fixtures/observations/prices_two_years.csv")
config = {"symbol": "AAPL", "field": "close"}
bars = pd.read_csv(prices, index_col="date")
series = bars.loc[bars.symbol == config["symbol"], config["field"]]
with TemporaryDirectory() as folder:
    ledger = Path(folder) / "experiments.jsonl"
    output = Path(folder) / "selection_returns.csv"
    series.pct_change(fill_method=None).iloc[1:].to_csv(output)
    tip = record_experiment(
        ledger, run_id=digest(output), strategy="AAPL", family="returns",
        configuration=config, inputs={"prices": digest(prices)},
        source_sha256=digest(source), outcome="completed",
        artifacts={"returns": output}, trials={"close": "completed"},
    )
    row, = verify(ledger, checkpoint=tip)
    assert row["data"]["configuration_sha256"] == fingerprint(config)
    assert row["data"]["artifacts"]["returns"] == digest(output)
```

This example fingerprints the guide containing the code. For a study, hash the executed source bundle.
The output digest identifies this single demonstration. Assign a unique run ID for each repeat, even if the files match.

## Preserve a decision

Store the exact input versions, parameters, daily returns, error details and selection rule outside the journal.
Hash these files before archiving them. Register the whole trial set, including variants that lost.
For example, the [journal test](../tests/unit/test_research_audit.py) records two rejected runs.
The second entry has sequence 2 and links to the first. Reusing the first ID raises `ValueError`.

A corrected run needs a new ID. Keep the prior entry. Preserve the journal and [checkpoint](research-audit.md) separately.
The writer reads each artifact into memory and scans the existing journal on every append.
The module has no shared server, retention policy or automatic backup.

[Experiment schema](../backtester/research/experiments.py) · [Journal implementation](../backtester/research/audit.py) · [Selection diagnostics](multiple-testing.md#selection-diagnostics)

## Configuration evidence in 0.23.0

The writer stores the canonical `configuration` and its `configuration_sha256` value together.
Supply only research settings. The writer rejects credential keys. Check values for sensitive text before submission.
The journal cannot recover source or input files from hashes.

## Changelog

- 2027-01-02 — Document configuration evidence in the local candidate — ADR-431.

- 2026-12-30 — Document trial registration and artifact verification in 0.18.0 — ff3841f.

## Roadmap

No further delivery date is set.
