"""SurrealDB Cloud adapter: customer-visible outcomes, never instance lifecycle."""

from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Sequence, cast
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
from numpy.typing import NDArray
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect
from websockets.typing import Subprotocol

from fvb.config import EngineConfig, TextConfig
from fvb.engines.base import Engine, PhaseStats, Row
from fvb.engines.surrealdb import _insert_bodies


@dataclass(frozen=True)
class HealthProbe:
    """A customer-observable managed-instance health sample."""

    healthy: bool
    latency_seconds: float
    row_count: int | None
    row_count_correct: bool | None
    version: str | None
    session_invalidated: bool
    reauthenticated: bool
    error: str | None
    metrics_available: bool = False
    metrics_note: str = "No instance CPU/RAM/restart counters are exposed by the database endpoint."


class CloudQueryError(RuntimeError):
    """One failed request with a stable classification and verbatim source error."""

    def __init__(self, classification: str, original: BaseException | str) -> None:
        self.classification = classification
        self.original = str(original)
        super().__init__(self.original)


def classify_cloud_error(error: BaseException) -> str:
    """Normalize only customer-observable failure classes, preserving the original separately."""
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return "client_timeout"
    if isinstance(error, ConnectionRefusedError):
        return "connection_refused"
    if isinstance(error, (ConnectionResetError, ConnectionClosed)):
        return "connection_reset"
    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code in {401, 403}:
            return "auth_failure"
        return "server_error"
    text = str(error).lower()
    if any(token in text for token in ("unauthorized", "forbidden", "authentication", "signin")):
        return "auth_failure"
    if "refused" in text:
        return "connection_refused"
    if any(token in text for token in ("reset", "closed without", "connection closed")):
        return "connection_reset"
    if isinstance(error, OSError):
        return "connection_reset"
    return "server_error"


def _required_env(name: str | None, purpose: str) -> str:
    if not name:
        raise CloudQueryError("auth_failure", f"no environment variable name configured for {purpose}")
    value = os.environ.get(name)
    if not value:
        raise CloudQueryError("auth_failure", f"required environment variable {name} is unset")
    return value


class SurrealDBCloudEngine(Engine):
    """Connect to one operator-provisioned Cloud database over HTTP or WebSocket."""

    name = "surrealdb_cloud"

    def __init__(self, workdir: Any, dimensions: int, timeout: int, memory_cap_bytes: int,
                 settings: EngineConfig, text: TextConfig,
                 rpc_override: Callable[[str, dict[str, object] | None],
                                        list[dict[str, object]]] | None = None) -> None:
        super().__init__(workdir, dimensions, timeout, memory_cap_bytes)
        self.settings = settings
        self.text = text
        self.text_score_zero_detected = False
        self.endpoint = ""
        self._client: httpx.Client | None = None
        self._ws: ClientConnection | None = None
        self._ws_authenticated = False
        self._rpc_override = rpc_override
        self.payload_limit_bytes = 64 * 1024
        self.load_max_rows = 1
        self.reauthentication_count = 0
        self.expected_rows: int | None = None
        self.deadline: float | None = None

    def managed(self) -> bool:
        return True

    def set_deadline(self, deadline: float) -> None:
        self.deadline = deadline

    def _request_timeout(self) -> float:
        if self.deadline is None:
            return float(self.timeout)
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise CloudQueryError("client_timeout", "hard Cloud cell/run wall-clock budget exhausted")
        return max(0.05, min(float(self.timeout), remaining))

    def _credentials(self) -> tuple[dict[str, str], httpx.BasicAuth | None]:
        mode = self.settings.auth_mode
        if mode == "bearer":
            return {"authorization": f"Bearer {_required_env(self.settings.token_env, 'bearer token')}"}, None
        if mode == "api_key":
            return {self.settings.api_key_header: _required_env(self.settings.api_key_env, 'API key')}, None
        if mode == "userpass":
            user = _required_env(self.settings.user_env, "user name")
            password = _required_env(self.settings.password_env, "password")
            return {}, httpx.BasicAuth(user, password)
        raise CloudQueryError("auth_failure", f"unsupported auth mode: {mode!r}")

    def _base_headers(self) -> dict[str, str]:
        headers, _ = self._credentials()
        return {
            **headers,
            "surreal-ns": self.settings.namespace,
            "surreal-db": self.settings.database,
            "accept": "application/json",
        }

    def prepare(self) -> None:
        """Do not create, resize, clear, or destroy a managed instance."""

    def start(self) -> float:
        """Fail-fast credential/connectivity preflight; never start a managed service."""
        started = time.perf_counter()
        if self._rpc_override is not None:
            self.endpoint = "injected-test-transport"
        else:
            self.endpoint = _required_env(self.settings.endpoint_env, "Cloud endpoint").rstrip("/")
            headers, auth = self._credentials()
            self._client = httpx.Client(timeout=self.timeout, auth=auth, headers=headers)
        probe = self.health_probe(expected_rows=None, reconnect=True)
        if not probe.healthy:
            raise CloudQueryError(classify_cloud_error(RuntimeError(probe.error or "preflight failed")),
                                  f"Cloud credential/connectivity preflight failed: {probe.error}")
        discovered = self.discover_payload_limit()
        # An operator cap isolates 'dies from large request bodies' from 'dies from
        # cumulative ingest volume'; it can only lower the empirical ceiling.
        cap = self.settings.max_request_bytes
        self.payload_limit_bytes = min(discovered, cap) if cap else discovered
        return time.perf_counter() - started

    def stop(self) -> None:
        """Close client sessions only; managed instance lifecycle is explicitly untouched."""
        if self._ws is not None:
            try:
                self._ws.close()
            except OSError:
                pass
        self._ws = None
        self._ws_authenticated = False
        if self._client is not None:
            self._client.close()
        self._client = None

    def cleanup(self) -> None:
        """There are intentionally no managed resources to clean up."""

    @staticmethod
    def _checked_payload(payload: dict[str, Any]) -> object:
        if "error" in payload:
            raise RuntimeError(f"SurrealDB RPC error: {payload['error']}")
        return payload.get("result")

    def _ws_url(self) -> str:
        parsed = urlsplit(self.endpoint)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return urlunsplit((scheme, parsed.netloc, parsed.path.rstrip("/") + "/rpc", "", ""))

    def _ws_call(self, method: str, params: list[object]) -> object:
        if self._ws is None:
            headers, _ = self._credentials()
            self._ws = connect(self._ws_url(), subprotocols=[Subprotocol("json")],
                               additional_headers=headers, open_timeout=self._request_timeout(),
                               close_timeout=5, max_size=None)
            if self.settings.auth_mode == "userpass":
                user = _required_env(self.settings.user_env, "user name")
                password = _required_env(self.settings.password_env, "password")
                if self.settings.auth_level == "root":
                    signin = {"user": user, "pass": password}
                else:
                    signin = {"namespace": self.settings.namespace,
                              "username": user, "password": password}
                    if self.settings.auth_level == "database":
                        signin["database"] = self.settings.database
                self._ws.send(json.dumps({"id": "signin", "method": "signin",
                                          "params": [signin]}))
                self._checked_payload(cast(dict[str, Any], json.loads(
                    self._ws.recv(timeout=self._request_timeout())
                )))
            elif self.settings.auth_mode == "bearer":
                token = _required_env(self.settings.token_env, "bearer token")
                self._ws.send(json.dumps({"id": "authenticate", "method": "authenticate",
                                          "params": [token]}))
                self._checked_payload(cast(dict[str, Any], json.loads(
                    self._ws.recv(timeout=self._request_timeout())
                )))
            self._ws.send(json.dumps({"id": "use", "method": "use", "params": [
                self.settings.namespace, self.settings.database,
            ]}))
            self._checked_payload(cast(dict[str, Any], json.loads(
                self._ws.recv(timeout=self._request_timeout())
            )))
            self._ws_authenticated = True
        self._ws.send(json.dumps({"id": 1, "method": method, "params": params}))
        return self._checked_payload(cast(dict[str, Any], json.loads(
            self._ws.recv(timeout=self._request_timeout())
        )))

    def _rpc(self, sql: str, variables: dict[str, object] | None = None) -> list[dict[str, object]]:
        try:
            if self._rpc_override is not None:
                return self._rpc_override(sql, variables)
            if self.settings.transport == "ws":
                result = self._ws_call("query", [sql, variables or {}])
            else:
                assert self._client is not None
                response = self._client.post(f"{self.endpoint}/rpc", headers=self._base_headers(), json={
                    "id": 1, "method": "query", "params": [sql, variables or {}],
                }, timeout=self._request_timeout())
                response.raise_for_status()
                result = self._checked_payload(cast(dict[str, Any], response.json()))
            statements = cast(list[dict[str, object]], result)
            for statement in statements:
                if statement.get("status") != "OK":
                    raise RuntimeError(f"SurrealDB statement failed: {statement}")
            return statements
        except CloudQueryError:
            raise
        except BaseException as error:
            raise CloudQueryError(classify_cloud_error(error), error) from error

    def _sql_with_client(self, client: httpx.Client, body: bytes) -> None:
        """POST one /sql body on a caller-owned client, so load workers stay independent."""
        try:
            response = client.post(f"{self.endpoint}/sql", headers={
                **self._base_headers(), "content-type": "text/plain",
            }, content=body, timeout=self._request_timeout())
            response.raise_for_status()
            statements = cast(list[dict[str, object]], response.json())
            for statement in statements:
                if statement.get("status") != "OK":
                    raise RuntimeError(f"SurrealDB statement failed: {statement}")
        except CloudQueryError:
            raise
        except BaseException as error:
            raise CloudQueryError(classify_cloud_error(error), error) from error

    def _sql(self, body: bytes) -> None:
        if self.settings.transport == "ws" or self._rpc_override is not None:
            self._rpc(body.decode())
            return
        try:
            assert self._client is not None
            response = self._client.post(f"{self.endpoint}/sql", headers={
                **self._base_headers(), "content-type": "text/plain",
            }, content=body, timeout=self._request_timeout())
            response.raise_for_status()
            statements = cast(list[dict[str, object]], response.json())
            for statement in statements:
                if statement.get("status") != "OK":
                    raise RuntimeError(f"SurrealDB statement failed: {statement}")
        except CloudQueryError:
            raise
        except BaseException as error:
            raise CloudQueryError(classify_cloud_error(error), error) from error

    def discover_payload_limit(self, maximum: int = 8 * 1024 * 1024) -> int:
        """Empirically find a conservative request ceiling using read-only padded queries.

        Probe through `_sql`, the same call path the loader uses, rather than `_rpc`. The two
        differ on HTTP: `_rpc` posts to /rpc and `_sql` posts to /sql, and those endpoints have
        different documented body limits (4 MiB and 1 MiB). Probing the wrong one sizes batches
        against a ceiling the loader cannot actually use, producing 413s mid-load. On WebSocket
        both route through the same socket, which is why this only bites HTTP transport.
        """
        if self._rpc_override is not None:
            # Fake transports can model a limit by rejecting padded queries.
            maximum = min(maximum, 1024 * 1024)
        last_good = 32 * 1024
        size = 64 * 1024
        while size <= maximum:
            query = "RETURN 1; /*" + ("p" * max(0, size - 32)) + "*/"
            try:
                self._sql(query.encode())
            except CloudQueryError as error:
                if error.classification in {"auth_failure", "connection_refused", "connection_reset",
                                            "client_timeout"}:
                    raise
                break
            last_good = size
            size *= 2
        return max(16 * 1024, int(last_good * 0.8))

    def load(self, rows: Iterable[Sequence[Row]]) -> PhaseStats:
        """Define the identical schema and adapt inserts below the observed request limit."""
        # A managed instance has no per-cell data directory, so every cell reuses the same
        # database and would collide with the previous cell's objects. Reset only this
        # benchmark's own objects; instance lifecycle is still never touched. Indexes are
        # removed with the table, but the analyzer is a separate object and must be named.
        schema = f"""
            REMOVE TABLE IF EXISTS item;
            REMOVE ANALYZER IF EXISTS fvb_ascii;
            DEFINE TABLE item SCHEMAFULL;
            DEFINE FIELD source_id ON item TYPE int;
            DEFINE FIELD tenant ON item TYPE string;
            DEFINE FIELD embedding ON item TYPE array<float, {self.dimensions}>;
            {"DEFINE FIELD content ON item TYPE string;" if self.text.enabled else ""}
            DEFINE INDEX item_tenant_idx ON item FIELDS tenant;
            DEFINE INDEX item_embedding_hnsw_idx ON item FIELDS embedding
                HNSW DIMENSION {self.dimensions} TYPE F32 DIST COSINE;
            {"DEFINE ANALYZER fvb_ascii TOKENIZERS class FILTERS lowercase,ascii;" if self.text.enabled else ""}
            {"DEFINE INDEX item_content_fulltext_idx ON item FIELDS content FULLTEXT ANALYZER fvb_ascii BM25;" if self.text.enabled else ""}
        """
        self._rpc(schema)
        started = time.perf_counter()
        workers = max(1, self.settings.load_workers)
        count = max_rows_used = max_bytes_used = 0
        adaptations: list[dict[str, int]] = []
        totals = threading.Lock()

        def load_batch(client: httpx.Client | None, batch: Sequence[Row]) -> None:
            """Load one batch sequentially, halving the failing chunk on a size rejection.

            A None client uses the engine's configured transport (WS, or a fake transport
            in tests); a supplied client is one worker's own independent HTTP connection.
            """
            nonlocal count, max_rows_used, max_bytes_used
            offset = 0
            max_rows = len(batch)
            while offset < len(batch):
                chunk = batch[offset:offset + max_rows]
                body, body_rows = next(iter(_insert_bodies(
                    chunk, len(chunk), self.payload_limit_bytes
                )))
                try:
                    if client is None:
                        self._sql(body)
                    else:
                        self._sql_with_client(client, body)
                    with totals:
                        count += body_rows
                        max_rows_used = max(max_rows_used, body_rows)
                        max_bytes_used = max(max_bytes_used, len(body))
                    offset += body_rows
                except CloudQueryError as error:
                    if error.classification != "server_error" or body_rows <= 1:
                        raise
                    previous = max_rows
                    max_rows = max(1, body_rows // 2)
                    with totals:
                        adaptations.append({"from_rows": previous, "to_rows": max_rows})

        if workers == 1 or self._rpc_override is not None:
            # Preserve the single-connection path exactly, including WS and fake transports.
            for batch in rows:
                load_batch(None, batch)
        else:
            # Loading is bound by server-side index insertion, not transport, so independent
            # HTTP connections parallelise it. Queries still use the configured transport.
            headers, auth = self._credentials()
            clients = [httpx.Client(timeout=self.timeout, auth=auth, headers=headers)
                       for _ in range(workers)]
            try:
                with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                    pending: set[concurrent.futures.Future[None]] = set()
                    for index, batch in enumerate(rows):
                        # Bound in-flight work so a 1M-row corpus is never fully materialised.
                        if len(pending) >= workers * 2:
                            done, pending = concurrent.futures.wait(
                                pending, return_when=concurrent.futures.FIRST_COMPLETED)
                            for future in done:
                                future.result()
                        pending.add(pool.submit(load_batch, clients[index % workers], batch))
                    for future in concurrent.futures.as_completed(pending):
                        future.result()
            finally:
                for client in clients:
                    client.close()

        self.expected_rows = count
        return PhaseStats(time.perf_counter() - started, count, 0, {
            "index_maintained_during_load": True,
            "text_index_maintained_during_load": self.text.enabled,
            "transport": self.settings.transport,
            "load_transport": "http" if workers > 1 else self.settings.transport,
            "load_workers": workers,
            "empirical_payload_limit_bytes": self.payload_limit_bytes,
            "max_request_rows": max_rows_used,
            "max_request_bytes": max_bytes_used,
            "adaptations": adaptations,
            "fairness_divergence": (
                f"Cloud payload-bound batches across {workers} concurrent HTTP writers; "
                "schema, rows, and index-during-load semantics unchanged"
                if workers > 1 else
                "Cloud payload-bound sequential batches; schema and rows unchanged"
            ),
        })

    def build_index(self) -> PhaseStats:
        return PhaseStats(0.0, details={"no_op": "index defined before load"})

    def _select(self, tenant: str | None, k: int, ef: int) -> str:
        predicate = f"embedding <|{k},{ef}|> $vec"
        if tenant is not None:
            predicate += " AND tenant = $tenant"
        return f"SELECT source_id FROM item WHERE {predicate};"

    def query(self, vector: NDArray[np.float32], tenant: str | None, k: int, ef: int,
              mode: str = "default") -> tuple[list[int], float]:
        started = time.perf_counter()
        rows = cast(list[dict[str, object]], self._rpc(self._select(tenant, k, ef), {
            "vec": np.asarray(vector, dtype=np.float32).tolist(), "tenant": tenant,
        })[0].get("result", []))
        return [int(cast(int, row["source_id"])) for row in rows], time.perf_counter() - started

    def explain(self, vector: NDArray[np.float32], tenant: str | None, k: int, ef: int,
                mode: str = "default") -> str:
        result = self._rpc("EXPLAIN " + self._select(tenant, k, ef), {
            "vec": np.asarray(vector, dtype=np.float32).tolist(), "tenant": tenant,
        })[0].get("result")
        return json.dumps(result, sort_keys=True)

    def plan_uses_index(self, plan: str) -> bool:
        return "item_embedding_hnsw_idx" in plan.lower() and "index" in plan.lower()

    def _text_select(self, tenant: str | None, k: int) -> str:
        tenant_clause = " AND tenant = $tenant" if tenant is not None else ""
        return ("SELECT source_id, search::score(0) AS score FROM item "
                f"WHERE content @0@ $text{tenant_clause} ORDER BY score DESC LIMIT {int(k)};")

    def text_query(self, query: str, tenant: str | None, k: int) -> tuple[list[int], float]:
        started = time.perf_counter()
        result = cast(list[dict[str, object]], self._rpc(
            self._text_select(tenant, k), {"text": query, "tenant": tenant}
        )[0].get("result", []))
        if result and all(float(cast(float, row.get("score", 0))) == 0 for row in result):
            self.text_score_zero_detected = True
        return [int(cast(int, row["source_id"])) for row in result], time.perf_counter() - started

    def text_explain(self, query: str, tenant: str | None, k: int) -> str:
        result = self._rpc("EXPLAIN " + self._text_select(tenant, k), {
            "text": query, "tenant": tenant,
        })[0].get("result")
        return json.dumps(result, sort_keys=True)

    def plan_uses_text_index(self, plan: str) -> bool:
        return "item_content_fulltext_idx" in plan.lower() and "index" in plan.lower()

    def _hybrid_statement(self, tenant: str | None, k: int, ef: int, candidates: int,
                          rrf_k: int) -> str:
        tenant_clause = " AND tenant = $tenant" if tenant is not None else ""
        return f"""
            LET $text_candidates = SELECT id, source_id, search::score(0) AS text_score
                FROM item WHERE content @0@ $text{tenant_clause}
                ORDER BY text_score DESC LIMIT {int(candidates)};
            LET $vector_candidates = SELECT id, source_id, vector::distance::knn() AS distance
                FROM item WHERE embedding <|{int(candidates)},{int(ef)}|> $vec{tenant_clause}
                ORDER BY distance ASC LIMIT {int(candidates)};
            RETURN search::rrf([$text_candidates, $vector_candidates], {int(k)}, {int(rrf_k)});
        """

    def hybrid_query(self, vector: NDArray[np.float32], query: str, tenant: str | None,
                     k: int, ef: int, candidates: int, rrf_k: int) -> tuple[list[int], float]:
        started = time.perf_counter()
        statements = self._rpc(self._hybrid_statement(tenant, k, ef, candidates, rrf_k), {
            "vec": np.asarray(vector, dtype=np.float32).tolist(), "text": query, "tenant": tenant,
        })
        result = cast(list[dict[str, object]], statements[-1].get("result", []))
        return [int(cast(int, row["source_id"])) for row in result], time.perf_counter() - started

    def hybrid_explain(self, vector: NDArray[np.float32], query: str, tenant: str | None,
                       k: int, ef: int, candidates: int, rrf_k: int) -> str:
        tenant_clause = " AND tenant = $tenant" if tenant is not None else ""
        sql = f"""
            EXPLAIN SELECT source_id, search::score(0) AS text_score FROM item
                WHERE content @0@ $text{tenant_clause} ORDER BY text_score DESC LIMIT {int(candidates)};
            EXPLAIN SELECT source_id, vector::distance::knn() AS distance FROM item
                WHERE embedding <|{int(candidates)},{int(ef)}|> $vec{tenant_clause}
                ORDER BY distance ASC LIMIT {int(candidates)};
        """
        statements = self._rpc(sql, {"vec": np.asarray(vector, dtype=np.float32).tolist(),
                                     "text": query, "tenant": tenant})
        return json.dumps([row.get("result") for row in statements], sort_keys=True)

    def version(self) -> dict[str, str]:
        if self._rpc_override is not None:
            return {"surrealdb": "fake", "service": "managed", "transport": self.settings.transport}
        try:
            assert self._client is not None
            response = self._client.get(f"{self.endpoint}/version", headers=self._base_headers(),
                                        timeout=self._request_timeout())
            response.raise_for_status()
            version = response.text.strip().strip('"')
        except BaseException as error:
            raise CloudQueryError(classify_cloud_error(error), error) from error
        return {"surrealdb": version, "service": "SurrealDB Cloud", "transport": self.settings.transport}

    def _probe_once(self, expected_rows: int | None) -> HealthProbe:
        started = time.perf_counter()
        self._rpc("RETURN 1; INFO FOR DB;")
        row_count: int | None = None
        if expected_rows is not None:
            statements = self._rpc("SELECT count() AS count FROM item GROUP ALL;")
            result = cast(list[dict[str, object]], statements[-1].get("result", []))
            row_count = int(cast(int, result[0].get("count", 0))) if result else 0
        versions = self.version()
        return HealthProbe(True, time.perf_counter() - started, row_count,
                           None if expected_rows is None else row_count == expected_rows,
                           versions.get("surrealdb"), False, False, None)

    def health_probe(self, expected_rows: int | None, reconnect: bool = False) -> HealthProbe:
        """Probe liveness and explicitly detect a lost/re-authenticated WS session."""
        started = time.perf_counter()
        had_session = self._ws is not None and self._ws_authenticated
        original_session = self._ws
        if reconnect and self._ws is not None:
            self._ws = None
            self._ws_authenticated = False
        try:
            probe = self._probe_once(expected_rows)
            reauthenticated = had_session and self._ws is not original_session
            return HealthProbe(**{**asdict(probe), "reauthenticated": reauthenticated})
        except CloudQueryError as first:
            if self.settings.transport != "ws" or not had_session:
                return HealthProbe(False, time.perf_counter() - started, None, None, None,
                                   False, False, first.original)
            self._ws = None
            self._ws_authenticated = False
            try:
                probe = self._probe_once(expected_rows)
                self.reauthentication_count += 1
                return HealthProbe(**{**asdict(probe), "session_invalidated": True,
                                      "reauthenticated": True})
            except CloudQueryError as second:
                return HealthProbe(False, time.perf_counter() - started, None, None, None,
                                   True, False, second.original)

    def recover(self, expected_rows: int | None, max_seconds: float,
                cadence_seconds: float = 2.0) -> HealthProbe:
        """Wait only within the cell budget and report time until service is customer-visible again."""
        started = time.perf_counter()
        last = self.health_probe(expected_rows)
        while not last.healthy and time.perf_counter() - started < max_seconds:
            time.sleep(min(cadence_seconds, max_seconds - (time.perf_counter() - started)))
            last = self.health_probe(expected_rows)
        return HealthProbe(**{**asdict(last), "latency_seconds": time.perf_counter() - started})

    def analyze(self) -> None:
        """SurrealDB Cloud exposes no equivalent operator-controlled ANALYZE step."""

    def background_maintenance_active(self) -> bool:
        return False

    def churn_once(self, operation: str, source_id: int, tenant: str,
                   vector: NDArray[np.float32]) -> None:
        if operation == "delete":
            self._rpc("DELETE type::record('item', $id);", {"id": source_id})
        else:
            self._rpc("UPSERT type::record('item', $id) MERGE {source_id: $id, tenant: $tenant, "
                      "embedding: $vec};", {"id": source_id, "tenant": tenant,
                                             "vec": np.asarray(vector, dtype=np.float32).tolist()})
