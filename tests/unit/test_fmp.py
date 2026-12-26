# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

import httpx
import pytest

from backtester.observations import fmp


@pytest.mark.parametrize("body", [{}, [], [{"symbol": "MSFT"}], ["redacted"]])
def test_bad_fmp_responses(body):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    with httpx.Client(transport=transport, base_url="https://example.invalid") as client:
        with pytest.raises(ValueError, match="nonempty"):
            fmp._fetch(client, "income-statement", "AAPL")


def test_no_retry_on_auth_error():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403, text="sensitive response content")

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://example.invalid"
    ) as client:
        with pytest.raises(RuntimeError, match="HTTP 403") as exc:
            fmp._fetch(client, "income-statement", "AAPL")
    assert len(calls) == 1 and "sensitive" not in str(exc.value)


def test_missing_key_and_existing_output(tmp_path, monkeypatch):
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    args = dict(instruments=["AAPL"], start=fmp.date(2023, 1, 1), end=fmp.date(2023, 2, 1))
    with pytest.raises(ValueError, match="FMP_API_KEY"):
        fmp.capture_fmp(tmp_path / "data", **args)
    with pytest.raises(FileExistsError):
        fmp.capture_fmp(tmp_path, **args)
