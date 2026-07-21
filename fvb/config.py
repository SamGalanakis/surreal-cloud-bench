"""Configuration loading and strict validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ChurnConfig:
    """Optional mixed mutation workload."""

    enabled: bool
    seconds: int
    target_ops_per_second: int


@dataclass(frozen=True)
class TextConfig:
    """Optional full-text and hybrid workload settings."""

    enabled: bool
    fts_candidates: int
    rrf_k: int
    topic_vocabulary_size: int = 60
    background_vocabulary_size: int = 2000


@dataclass(frozen=True)
class SuiteConfig:
    """Benchmark suite selection."""

    vector: bool
    fts: bool
    hybrid: bool


@dataclass(frozen=True)
class EngineConfig:
    """Engine launch configuration."""

    mode: str
    image: str | None = None
    version: str | None = None
    binary: str | None = None
    storage: str = "rocksdb"
    transport: str = "http"
    endpoint_env: str | None = None
    auth_mode: str | None = None
    auth_level: str = "database"
    token_env: str | None = None
    user_env: str | None = None
    password_env: str | None = None
    api_key_env: str | None = None
    api_key_header: str = "x-api-key"
    namespace: str = "fvb"
    database: str = "bench"
    load_workers: int = 1
    max_request_bytes: int | None = None


@dataclass(frozen=True)
class CloudInstanceConfig:
    """Operator-declared managed instance shape; Cloud does not expose host sizing."""

    provider_region: str
    instance_type: str
    declared_vcpus: float
    declared_ram_gib: float
    compute_node_count: int
    plan: str
    hourly_rate_usd: float


@dataclass(frozen=True)
class CostConfig:
    """Cost declaration and hard runtime limits for paid runs."""

    estimated_cell_minutes: float
    spend_threshold_usd: float
    acknowledged: bool
    run_wall_clock_minutes: float
    cell_wall_clock_minutes: float


@dataclass(frozen=True)
class CloudConfig:
    """Managed-service metadata and cost controls."""

    instance: CloudInstanceConfig
    cost: CostConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated benchmark matrix and workload parameters."""

    seed: int
    measurement_state: str
    dimensions: tuple[int, ...]
    scales: tuple[int, ...]
    selectivities: tuple[float, ...]
    ef_values: tuple[int, ...]
    n_queries: int
    k: int
    clusters: int
    cluster_sigma: float
    batch_size: int
    settle_seconds: int
    client_timeout_seconds: int
    memory_cap_gib: float
    data_chunk_rows: int
    ground_truth_batch_rows: int
    postgres_modes: tuple[str, ...]
    suites: SuiteConfig
    query_topics: str
    text: TextConfig
    churn: ChurnConfig
    engines: dict[str, tuple[EngineConfig, ...]]
    cloud: CloudConfig | None = None

    @property
    def memory_cap_bytes(self) -> int:
        """Return the configured cap in bytes."""
        return int(self.memory_cap_gib * 1024**3)

    def normalized(self) -> dict[str, Any]:
        """Return a JSON-serializable normalized representation."""
        return asdict(self)

    def sha256(self) -> str:
        """Return the stable hash of the normalized configuration."""
        raw = json.dumps(self.normalized(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


_TOP_KEYS = {
    "seed", "dimensions", "scales", "selectivities", "ef_values", "n_queries", "k",
    "clusters", "cluster_sigma", "batch_size", "settle_seconds", "client_timeout_seconds",
    "memory_cap_gib", "data_chunk_rows", "ground_truth_batch_rows", "postgres_modes", "churn",
    "engines", "text", "suites", "query_topics", "measurement_state", "cloud",
}


def _positive(value: Any, name: str, *, allow_float: bool = False) -> int | float:
    kind = (int, float) if allow_float else int
    if isinstance(value, bool) or not isinstance(value, kind) or value <= 0:
        raise ValueError(f"{name} must be a positive {'number' if allow_float else 'integer'}")
    return float(value) if allow_float else int(value)


def _nonnegative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{name} must be a non-negative number")
    return float(value)


def _engine(name: str, raw: Any, defaults: dict[str, Any] | None = None) -> EngineConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"engines.{name} must be a mapping")
    values = {**(defaults or {}), **raw}
    allowed_keys = {
        "mode", "image", "version", "binary", "storage", "transport", "endpoint_env",
        "auth_mode", "auth_level", "token_env", "user_env", "password_env", "api_key_env",
        "api_key_header", "namespace", "database", "load_workers", "max_request_bytes",
    }
    unknown = set(values) - allowed_keys
    if unknown:
        raise ValueError(f"unknown engines.{name} keys: {sorted(unknown)}")
    mode = values.get("mode")
    if name == "surrealdb":
        allowed = {"docker", "binary"}
    elif name == "surrealdb_cloud":
        allowed = {"cloud"}
    else:
        allowed = {"docker", "local"}
    if mode not in allowed:
        raise ValueError(f"engines.{name}.mode must be one of {sorted(allowed)}")
    if mode == "docker" and not values.get("image"):
        raise ValueError(f"engines.{name}.image is required for Docker mode")
    storage = values.get("storage", "rocksdb")
    transport = values.get("transport", "ws" if name == "surrealdb_cloud" else "http")
    if name in {"surrealdb", "surrealdb_cloud"}:
        if name == "surrealdb" and storage not in {"rocksdb", "tikv"}:
            raise ValueError("engines.surrealdb.storage must be one of ['rocksdb', 'tikv']")
        if transport not in {"http", "ws"}:
            raise ValueError("engines.surrealdb.transport must be one of ['http', 'ws']")
        if name == "surrealdb_cloud":
            if not values.get("endpoint_env"):
                raise ValueError("engines.surrealdb_cloud.endpoint_env is required")
            auth_mode = values.get("auth_mode")
            if auth_mode not in {"bearer", "userpass", "api_key"}:
                raise ValueError("engines.surrealdb_cloud.auth_mode must be bearer, userpass, or api_key")
            if auth_mode == "bearer" and not values.get("token_env"):
                raise ValueError("bearer auth requires engines.surrealdb_cloud.token_env")
            if auth_mode == "userpass" and not (
                values.get("user_env") and values.get("password_env")
            ):
                raise ValueError("userpass auth requires user_env and password_env")
            if auth_mode == "api_key" and not values.get("api_key_env"):
                raise ValueError("api_key auth requires engines.surrealdb_cloud.api_key_env")
            if int(values.get("load_workers", 1)) < 1:
                raise ValueError("engines.surrealdb_cloud.load_workers must be >= 1")
            if values.get("auth_level", "database") not in {"root", "namespace", "database"}:
                raise ValueError("engines.surrealdb_cloud.auth_level must be root, namespace, or database")
    elif "storage" in values or "transport" in values:
        raise ValueError(f"engines.{name} does not support storage or transport")
    return EngineConfig(mode=mode, image=values.get("image"), version=values.get("version"),
                        binary=values.get("binary"), storage=storage, transport=transport,
                        endpoint_env=values.get("endpoint_env"), auth_mode=values.get("auth_mode"),
                        auth_level=values.get("auth_level", "database"),
                        token_env=values.get("token_env"), user_env=values.get("user_env"),
                        password_env=values.get("password_env"), api_key_env=values.get("api_key_env"),
                        api_key_header=values.get("api_key_header", "x-api-key"),
                        namespace=values.get("namespace", "fvb"),
                        database=values.get("database", "bench"),
                        load_workers=int(values.get("load_workers", 1)),
                        max_request_bytes=(int(values["max_request_bytes"])
                                           if values.get("max_request_bytes") else None))


def _engine_matrix(name: str, raw: Any) -> tuple[EngineConfig, ...]:
    """Validate one engine and expand its optional explicit cell variants."""
    if not isinstance(raw, dict):
        raise ValueError(f"engines.{name} must be a mapping")
    variants = raw.get("variants")
    base = {key: value for key, value in raw.items() if key != "variants"}
    if variants is None:
        return (_engine(name, base),)
    if name not in {"surrealdb", "surrealdb_cloud"}:
        raise ValueError("only engines.surrealdb supports variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("engines.surrealdb.variants must be a non-empty list")
    expanded = tuple(_engine(name, variant, base) for variant in variants)
    identities = [(variant.storage, variant.transport) for variant in expanded]
    if len(set(identities)) != len(identities):
        raise ValueError("engines.surrealdb.variants must have unique storage/transport pairs")
    return expanded


def load_config(path: Path) -> BenchmarkConfig:
    """Load and validate a benchmark YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    # Text is optional so pre-extension vector-only configurations keep working unchanged.
    missing = (_TOP_KEYS - {"text", "suites", "query_topics", "measurement_state", "cloud"}) - set(raw)
    unknown = set(raw) - _TOP_KEYS
    if missing or unknown:
        raise ValueError(f"configuration keys: missing={sorted(missing)}, unknown={sorted(unknown)}")

    dimensions = tuple(raw["dimensions"])
    scales = tuple(raw["scales"])
    selectivities = tuple(float(v) for v in raw["selectivities"])
    ef_values = tuple(raw["ef_values"])
    if not dimensions or any(not isinstance(v, int) or v <= 0 for v in dimensions):
        raise ValueError("dimensions must contain positive integers")
    if tuple(sorted(set(dimensions))) != dimensions:
        raise ValueError("dimensions must be unique and ascending for cheap-first execution")
    if not scales or any(not isinstance(v, int) or v <= 0 for v in scales):
        raise ValueError("scales must contain positive integers")
    if tuple(sorted(set(scales))) != scales:
        raise ValueError("scales must be unique and ascending")
    if not selectivities or 1.0 not in selectivities or any(v <= 0 or v > 1 for v in selectivities):
        raise ValueError("selectivities must be in (0, 1] and include 1.0")
    filtered_sum = sum(v for v in selectivities if v < 1)
    if filtered_sum >= 1:
        raise ValueError("filtered selectivities must sum to less than 1 for disjoint tenants")
    if not ef_values or any(not isinstance(v, int) or v <= 0 for v in ef_values):
        raise ValueError("ef_values must contain positive integers")
    if raw["k"] != 10:
        raise ValueError("k must be 10 because the report contract is recall@10")
    modes = tuple(raw["postgres_modes"])
    valid_modes = {"default", "strict_order", "relaxed_order"}
    if not modes or set(modes) - valid_modes:
        raise ValueError(f"postgres_modes must be drawn from {sorted(valid_modes)}")

    churn_raw = raw["churn"]
    if not isinstance(churn_raw, dict) or set(churn_raw) != {
        "enabled", "seconds", "target_ops_per_second"
    }:
        raise ValueError("churn requires enabled, seconds, and target_ops_per_second")
    if not isinstance(churn_raw["enabled"], bool):
        raise ValueError("churn.enabled must be boolean")
    text_raw = raw.get("text", {"enabled": False, "fts_candidates": 40, "rrf_k": 60})
    text_keys = {
        "enabled", "fts_candidates", "rrf_k", "topic_vocabulary_size",
        "background_vocabulary_size",
    }
    if not isinstance(text_raw, dict):
        raise ValueError("text must be a mapping")
    if set(text_raw) - text_keys:
        raise ValueError(f"text has unknown keys: {sorted(set(text_raw) - text_keys)}")
    if not {"enabled", "fts_candidates", "rrf_k"} <= set(text_raw):
        raise ValueError("text requires enabled, fts_candidates, and rrf_k")
    if not isinstance(text_raw["enabled"], bool):
        raise ValueError("text.enabled must be boolean")
    if int(text_raw.get("topic_vocabulary_size", 60)) < 6:
        raise ValueError("text.topic_vocabulary_size must be at least 6")
    suites_raw = raw.get("suites", {"vector": True, "fts": True, "hybrid": True})
    if not isinstance(suites_raw, dict) or set(suites_raw) != {"vector", "fts", "hybrid"}:
        raise ValueError("suites requires exactly vector, fts, and hybrid")
    if any(not isinstance(value, bool) for value in suites_raw.values()):
        raise ValueError("suites.vector, suites.fts, and suites.hybrid must be boolean")
    query_topics = raw.get("query_topics", "global")
    if query_topics not in {"global", "tenant_present"}:
        raise ValueError("query_topics must be one of ['global', 'tenant_present']")
    measurement_state = raw.get("measurement_state", "fresh")
    if measurement_state not in {"fresh", "steady"}:
        raise ValueError("measurement_state must be one of ['fresh', 'steady']")
    engines_raw = raw["engines"]
    if (not isinstance(engines_raw, dict) or not engines_raw or
            set(engines_raw) - {"surrealdb", "surrealdb_cloud", "postgres"}):
        raise ValueError("engines must define one or more supported engines")

    cloud: CloudConfig | None = None
    cloud_raw = raw.get("cloud")
    if "surrealdb_cloud" in engines_raw:
        if not isinstance(cloud_raw, dict) or set(cloud_raw) != {"instance", "cost"}:
            raise ValueError("cloud requires exactly instance and cost mappings")
        instance = cloud_raw["instance"]
        cost = cloud_raw["cost"]
        instance_keys = {"provider_region", "instance_type", "declared_vcpus",
                         "declared_ram_gib", "compute_node_count", "plan", "hourly_rate_usd"}
        cost_keys = {"estimated_cell_minutes", "spend_threshold_usd", "acknowledged",
                     "run_wall_clock_minutes", "cell_wall_clock_minutes"}
        if not isinstance(instance, dict) or set(instance) != instance_keys:
            raise ValueError(f"cloud.instance requires exactly {sorted(instance_keys)}")
        if not isinstance(cost, dict) or set(cost) != cost_keys:
            raise ValueError(f"cloud.cost requires exactly {sorted(cost_keys)}")
        if instance["plan"] not in {"Start", "Scale"}:
            raise ValueError("cloud.instance.plan must be Start or Scale")
        if not isinstance(cost["acknowledged"], bool):
            raise ValueError("cloud.cost.acknowledged must be boolean")
        cloud = CloudConfig(
            CloudInstanceConfig(
                str(instance["provider_region"]), str(instance["instance_type"]),
                float(_positive(instance["declared_vcpus"], "cloud.instance.declared_vcpus", allow_float=True)),
                float(_positive(instance["declared_ram_gib"], "cloud.instance.declared_ram_gib", allow_float=True)),
                int(_positive(instance["compute_node_count"], "cloud.instance.compute_node_count")),
                str(instance["plan"]),
                _nonnegative_number(instance["hourly_rate_usd"],
                                    "cloud.instance.hourly_rate_usd"),
            ),
            CostConfig(
                float(_positive(cost["estimated_cell_minutes"], "cloud.cost.estimated_cell_minutes", allow_float=True)),
                float(_positive(cost["spend_threshold_usd"], "cloud.cost.spend_threshold_usd", allow_float=True)),
                bool(cost["acknowledged"]),
                float(_positive(cost["run_wall_clock_minutes"], "cloud.cost.run_wall_clock_minutes", allow_float=True)),
                float(_positive(cost["cell_wall_clock_minutes"], "cloud.cost.cell_wall_clock_minutes", allow_float=True)),
            ),
        )
    elif cloud_raw is not None:
        raise ValueError("cloud is only valid when surrealdb_cloud is configured")

    return BenchmarkConfig(
        seed=int(raw["seed"]), measurement_state=measurement_state,
        dimensions=dimensions, scales=scales,
        selectivities=selectivities, ef_values=ef_values,
        n_queries=int(_positive(raw["n_queries"], "n_queries")),
        k=int(_positive(raw["k"], "k")), clusters=int(_positive(raw["clusters"], "clusters")),
        cluster_sigma=float(_positive(raw["cluster_sigma"], "cluster_sigma", allow_float=True)),
        batch_size=int(_positive(raw["batch_size"], "batch_size")),
        settle_seconds=int(_positive(raw["settle_seconds"], "settle_seconds")),
        client_timeout_seconds=int(_positive(raw["client_timeout_seconds"], "client_timeout_seconds")),
        memory_cap_gib=float(_positive(raw["memory_cap_gib"], "memory_cap_gib", allow_float=True)),
        data_chunk_rows=int(_positive(raw["data_chunk_rows"], "data_chunk_rows")),
        ground_truth_batch_rows=int(_positive(raw["ground_truth_batch_rows"], "ground_truth_batch_rows")),
        postgres_modes=modes,
        suites=SuiteConfig(
            vector=suites_raw["vector"], fts=suites_raw["fts"],
            hybrid=suites_raw["hybrid"],
        ),
        query_topics=query_topics,
        text=TextConfig(
            enabled=text_raw["enabled"],
            fts_candidates=int(_positive(text_raw["fts_candidates"], "text.fts_candidates")),
            rrf_k=int(_positive(text_raw["rrf_k"], "text.rrf_k")),
            topic_vocabulary_size=int(_positive(
                text_raw.get("topic_vocabulary_size", 60), "text.topic_vocabulary_size"
            )),
            background_vocabulary_size=int(_positive(
                text_raw.get("background_vocabulary_size", 2000),
                "text.background_vocabulary_size",
            )),
        ),
        churn=ChurnConfig(churn_raw["enabled"], int(_positive(churn_raw["seconds"], "churn.seconds")),
                          int(_positive(churn_raw["target_ops_per_second"], "churn.target_ops_per_second"))),
        engines={name: _engine_matrix(name, value) for name, value in engines_raw.items()},
        cloud=cloud,
    )
