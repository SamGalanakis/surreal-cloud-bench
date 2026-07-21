from __future__ import annotations

from dataclasses import replace
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from fvb.config import EngineConfig, TextConfig, load_config
from fvb.engines.surrealdb_cloud import (
    CloudQueryError,
    SurrealDBCloudEngine,
    classify_cloud_error,
)
from fvb.runner import BenchmarkRunner
from fvb.report import generate_report


def _settings() -> EngineConfig:
    return EngineConfig(mode="cloud", transport="ws", endpoint_env="TEST_ENDPOINT",
                        auth_mode="bearer", token_env="TEST_TOKEN")


def _text() -> TextConfig:
    return TextConfig(enabled=True, fts_candidates=40, rrf_k=60)


def test_query_construction_is_identical_documented_knn_form() -> None:
    engine = SurrealDBCloudEngine(Path("."), 64, 2, 0, _settings(), _text(),
                                  rpc_override=lambda sql, variables: [])
    assert engine._select("tenant_s0_1", 10, 64) == (
        "SELECT source_id FROM item WHERE embedding <|10,64|> $vec AND tenant = $tenant;"
    )
    hybrid = engine._hybrid_statement("tenant_s0_1", 10, 64, 40, 60)
    assert "embedding <|40,64|> $vec AND tenant = $tenant" in hybrid
    assert "search::rrf([$text_candidates, $vector_candidates], 10, 60)" in hybrid


@pytest.mark.parametrize("error,expected", [
    (httpx.ReadTimeout("late"), "client_timeout"),
    (ConnectionResetError("reset"), "connection_reset"),
    (ConnectionRefusedError("refused"), "connection_refused"),
    (RuntimeError("unauthorized"), "auth_failure"),
    (RuntimeError("query failed"), "server_error"),
])
def test_error_classification(error: BaseException, expected: str) -> None:
    assert classify_cloud_error(error) == expected


def test_payload_discovery_stops_at_fake_limit() -> None:
    def rpc(sql: str, variables: dict[str, object] | None) -> list[dict[str, object]]:
        if len(sql) > 150_000:
            raise CloudQueryError("server_error", "request too large")
        return [{"status": "OK", "result": [1]}]

    engine = SurrealDBCloudEngine(Path("."), 64, 2, 0, _settings(), _text(),
                                  rpc_override=rpc)
    assert engine.discover_payload_limit() == int(128 * 1024 * 0.8)


def test_load_batch_size_adapts_without_replaying_completed_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = SurrealDBCloudEngine(
        Path("."), 4, 2, 0, _settings(), TextConfig(False, 40, 60),
        rpc_override=lambda sql, variables: [{"status": "OK", "result": []}],
    )
    engine.payload_limit_bytes = 1024 * 1024
    accepted_ids: list[int] = []

    def bounded_sql(body: bytes) -> None:
        documents = body.count(b'"source_id"')
        if documents > 2:
            raise CloudQueryError("server_error", "request too large")
        for row_id in range(5):
            if f'"source_id":{row_id}'.encode() in body:
                accepted_ids.append(row_id)

    monkeypatch.setattr(engine, "_sql", bounded_sql)
    vector = np.zeros(4, dtype=np.float32)
    result = engine.load([[(index, "tenant_background", vector) for index in range(5)]])
    assert result.rows == 5
    assert sorted(accepted_ids) == list(range(5))
    assert result.details is not None
    assert result.details["adaptations"]


def test_restart_detection_reauthenticates_lost_session(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = SurrealDBCloudEngine(Path("."), 64, 2, 0, _settings(), _text(),
                                  rpc_override=lambda sql, variables: [])
    engine.settings = EngineConfig(mode="cloud", transport="ws", endpoint_env="TEST_ENDPOINT",
                                   auth_mode="bearer", token_env="TEST_TOKEN")
    engine._ws = object()  # type: ignore[assignment]
    engine._ws_authenticated = True
    calls = 0

    def probe(expected: int | None) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise CloudQueryError("connection_reset", "lost session")
        from fvb.engines.surrealdb_cloud import HealthProbe
        return HealthProbe(True, 0.01, 5, True, "3.2.1", False, False, None)

    monkeypatch.setattr(engine, "_probe_once", probe)
    result = engine.health_probe(5)
    assert result.session_invalidated is True
    assert result.reauthenticated is True
    assert engine.reauthentication_count == 1


def test_cost_estimate_and_ack_gate() -> None:
    # Derive the expectation from the config rather than hard-coding a dollar amount:
    # the declared tier is operator-owned and changes whenever the instance is resized.
    config = load_config(Path("configs/cloud-ladder.yaml"))
    runner = BenchmarkRunner(config, Path("/tmp/fvb-cost-test"), ("surrealdb_cloud",))
    estimate = runner.cost_estimate()
    assert estimate is not None
    assert estimate["cell_count"] == 3
    def _number(value: object) -> float:
        assert isinstance(value, (int, float))
        return float(value)

    expected = (_number(estimate["cell_count"]) * _number(estimate["estimated_cell_minutes"]) / 60
                * _number(estimate["declared_hourly_rate_usd"]))
    assert estimate["estimated_total_usd"] == pytest.approx(expected)

    # The acknowledgement gate is a property of the runner, not of the checked-in tier,
    # so exercise it against an explicitly un-acknowledged copy of the config.
    assert config.cloud is not None
    ungated_config = replace(
        config, cloud=replace(config.cloud, cost=replace(config.cloud.cost, acknowledged=False))
    )
    ungated = BenchmarkRunner(ungated_config, Path("/tmp/fvb-cost-test"), ("surrealdb_cloud",))
    with pytest.raises(RuntimeError, match="yes-i-accept-cost"):
        ungated._validate_cost_acceptance(ungated.cost_estimate())


def test_cloud_secrets_are_environment_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_TOKEN", raising=False)
    engine = SurrealDBCloudEngine(Path("."), 64, 2, 0, _settings(), _text())
    with pytest.raises(CloudQueryError, match="TEST_TOKEN"):
        engine._credentials()
    monkeypatch.setenv("TEST_TOKEN", "secret-from-environment")
    headers, _ = engine._credentials()
    assert headers["authorization"] == "Bearer secret-from-environment"


def test_cloud_request_timeout_obeys_hard_deadline() -> None:
    engine = SurrealDBCloudEngine(Path("."), 64, 120, 0, _settings(), _text(),
                                  rpc_override=lambda sql, variables: [])
    engine.set_deadline(time.monotonic() - 0.01)
    with pytest.raises(CloudQueryError, match="wall-clock budget exhausted") as caught:
        engine._request_timeout()
    assert caught.value.classification == "client_timeout"


def test_cloud_report_replaces_memory_chart_with_health_panel(tmp_path: Path) -> None:
    config = load_config(Path("configs/cloud-smoke.yaml"))
    metadata = {
        "config_sha256": config.sha256(), "hostname": "test", "platform": "test",
        "python": "3.13", "config": config.normalized(),
        "cloud_instance": config.normalized()["cloud"]["instance"],
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    events = [
        {"event": "load_complete", "cell_id": "surrealdb_cloud-d64-n5000",
         "rows_per_second": 100.0, "time_to_queryable_seconds": 50.0},
        {"event": "cloud_query_failure", "cell_id": "surrealdb_cloud-d64-n5000",
         "outcome": "connection_reset", "time_to_recover_seconds": 3.0,
         "restart_observed": True},
        {"event": "cell_complete", "cell_id": "surrealdb_cloud-d64-n5000",
         "outcome": "ok", "restart_events": 1,
         "outcome_classification_breakdown": {"success": 7, "connection_reset": 1}},
    ]
    (tmp_path / "events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events), encoding="utf-8"
    )
    generate_report(tmp_path)
    assert (tmp_path / "charts" / "cloud-failure-health-panel.svg").exists()
    assert not (tmp_path / "charts" / "memory-vs-scale-d64.svg").exists()


def test_parallel_load_writes_every_row_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # Concurrency must not drop or duplicate rows: the corpus is the benchmark's ground truth.
    settings = EngineConfig(mode="cloud", transport="ws", endpoint_env="TEST_ENDPOINT",
                            auth_mode="bearer", token_env="TEST_TOKEN", load_workers=6)
    engine = SurrealDBCloudEngine(Path("."), 4, 2, 0, settings, TextConfig(False, 40, 60))
    engine.endpoint = "http://injected"
    engine.payload_limit_bytes = 1024 * 1024
    monkeypatch.setenv("TEST_TOKEN", "token")
    monkeypatch.setattr(engine, "_rpc", lambda *a, **k: [])

    seen: list[int] = []
    lock = __import__("threading").Lock()

    def record(_client: object, body: bytes) -> None:
        text = body.decode()
        with lock:
            for row_id in range(500):
                if f'"source_id":{row_id},' in text or f'"source_id":{row_id}}}' in text:
                    seen.append(row_id)

    monkeypatch.setattr(engine, "_sql_with_client", record)
    vector = np.zeros(4, dtype=np.float32)
    batches = [[(i, "tenant_background", vector) for i in range(start, start + 50)]
               for start in range(0, 500, 50)]
    stats = engine.load(batches)

    assert stats.rows == 500
    assert sorted(seen) == list(range(500)), "rows were dropped or duplicated under concurrency"
    assert stats.details is not None
    assert stats.details["load_workers"] == 6
