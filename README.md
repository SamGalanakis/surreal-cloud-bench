# ⚠️ AI-GENERATED · UNVERIFIED

**Everything here — code, results, charts — was written by AI agents and has not been reviewed by a human. Reproduce before you trust it.**

---

# surreal-cloud-bench

> **Cost warning:** runs target a provisioned Cloud instance billed by the hour. The tested
> `Start` / `4xlarge` single node is **$2.409/hour before storage, backups, and transfer**. Run
> the dry-run, inspect its estimate, and pause the instance immediately after collecting
> evidence — a runner wall-clock budget stops the run but cannot stop billing.

## Current result: the 1M corpus cannot be loaded at all

As of 21 July 2026 this benchmark has **not been able to measure queries at 1M × 1024**, because
no ingestion path we have tried survives long enough to finish loading. Every attempt killed the
instance, which then restarted.

Instance: `Start` / `4xlarge`, **16 vCPU, 64 GB RAM**, single node, 256 GB storage,
AWS eu-west-1, SurrealDB **3.2.1** — the largest single-node tier SurrealDB Cloud offers.
Workload: 1,000,000 rows of `source_id: int`, `tenant: string`,
`embedding: array<float, 1024>`, with an `HNSW DIMENSION 1024 TYPE F32 DIST COSINE` index and a
plain index on `tenant`. Raw corpus ≈ 4.2 GB as float32.

| attempt | request bodies | transport | died at | elapsed |
|---|---|---|---|---|
| 6 concurrent writers | 6.7 MB | HTTP | 18,875 rows | ~2 min |
| sequential | 6.7 MB | WebSocket | 114,600 rows | 8 min 32 s |
| sequential | 512 KB | WebSocket | 83,896 rows | 8 min 52 s |

Customer-visible failure was HTTP 503 or `sent 1011 (internal error) keepalive ping timeout`,
with the WebSocket session invalidated. After the third attempt the ingress returned
`upstream connect error` for a period before the instance returned.

What this rules out:

- **Request body size.** A 13× reduction changed nothing; both sequential runs died at
  essentially the same elapsed time.
- **Concurrency as root cause.** Sequential loads die too. Concurrency only makes it happen
  sooner.
- **Exhausting the provisioned resources.** At failure the dashboard showed roughly **8 GB of
  64 GB** memory and **1.5–2 of 16 vCPU**. The instance falls over at about an eighth of its
  memory and a tenth of its compute.

The dashboard's sampling interval is unknown, so a memory spike between samples would be
invisible. "Died at 8 GB" and "spiked past 64 GB faster than the metric sampled, then OOMed"
are both consistent with the evidence, and cannot be distinguished without Cloud host logs.

For load rates, the concurrency limit, and the compute-utilisation observation, see
[docs/cloud-observations.md](docs/cloud-observations.md). For the issue-tracker and
documentation research behind the analysis, including two open unfixed 3.2.x OOM reports that
match this signature, see [docs/research-bulk-ingestion.md](docs/research-bulk-ingestion.md).

Measured dead ends, so they are not re-tried: the `/import` endpoint (296 rows/s against 217
sequential — `OPTION IMPORT` does **not** disable index maintenance in the 3.2 source), and
loading bare then building the index afterwards (93 rows/s effective, worse). Untried and
recommended next: array-form `INSERT` with `RETURN NONE`, then DiskANN.

This private repository applies the published `filtered-vector-bench` battery to SurrealDB Cloud.
It exists because the vendor answered sizing questions by recommending that users run indicative
tests on Cloud Scale. The question is deliberately narrow: does the identical 1024-dimensional,
100k/300k/1M filtered-vector, BM25, and single-statement hybrid RRF workload complete on the
vendor-managed service, or does it become customer-visible as errors, timeouts, resets, session
loss, restart/recovery, or terminal failure?

This repository and its results are private and are not published. The self-hosted reference is a
separate public repository. Do not confuse unreviewed Cloud observations with vendor benchmarks.

## What Cloud changes

Cloud does not expose `/proc`, process trees, RSS/PSS, the datastore directory, `MemoryMax`, or
service lifecycle. The harness does not manufacture substitutes. For `surrealdb_cloud` cells it
records:

- every query as success, server error (verbatim plus normalized class), client timeout,
  connection reset, connection refused, or auth failure;
- a database probe before and after each suite and on every failure (`RETURN 1`, `INFO FOR DB`,
  row count, and server version);
- WebSocket session invalidation, re-authentication, recovery time, post-failure row-count
  integrity, and whether later queries succeed;
- the complete per-query latency series, existing p50/p95, recall/nDCG, and underfill;
- the exact operator-declared plan, instance type, region, vCPU, RAM, node count, and hourly rate.

Surrealist has CPU, memory, storage, connection, latency, and log views, but the database endpoint
does not expose those control-plane series. Export them manually if the UI offers export during the
run and keep them beside the results; the harness states `host_metrics_available: false` rather
than leaving an ambiguous blank. Cloud reports replace the memory chart with a failure/health panel.

## Credentials

Secrets and the private instance endpoint are environment-only. Copy `.env.example`, source it in
your shell, and never commit it. The default Cloud config uses WebSocket and a bearer token:

```bash
export SURREAL_CLOUD_ENDPOINT='https://your-instance-endpoint'
export SURREAL_CLOUD_TOKEN='your-token'
```

The adapter also supports:

- `auth_mode: userpass` with configured user/password environment-variable names and
  `auth_level: root`, `namespace`, or `database`;
- `auth_mode: api_key` with a configured key environment-variable name and custom header name;
- `transport: http` for the same `/rpc` and `/sql` paths.

WS is the Cloud default because it is the primary documented managed connection. Local SurrealDB
continues to default to HTTP. `scripts/check_secrets.py` scans tracked files for token, key, and
private endpoint patterns; CI runs it before tests.

## Manual provisioning runbook

No supported machine-authenticated management API was found (see “Investigation verdict”), so the
harness never creates, resizes, pauses, or destroys an instance.

1. Sign in to Surrealist/SurrealDB Cloud and deploy in the same region as the benchmark client.
2. For `cloud-smoke.yaml`, select **Start / `free`** (0.25 vCPU, 1 GiB, one node,
   currently declared at $0/hour). Use a fresh `fvb` namespace and `bench` database. If the free
   tier rejects an index feature or misses the 20-minute cell budget, preserve that result before
   moving to `small-dev`; do not silently change the declared tier.
3. Validate credentials with the smoke. The first paid network operation is a credential,
   connectivity, version, database-info, and row-count preflight; request-size probing is read-only.
4. For `cloud-ladder.yaml` and `cloud-1m-probe.yaml`, select **Scale / `4xlarge-scale`**, three
   compute nodes (16 vCPU and 64 GiB declared per node, $3.071/node/hour; $9.213/hour declared
   cluster compute). This is the largest publicly listed Scale node and gives the managed service
   at least the local experiment’s 48 GiB per-process cap in declared per-node RAM.
5. Confirm the YAML metadata exactly matches what Surrealist shows. Rates change; update the
   operator-supplied hourly rate before accepting cost.
6. Keep the instance otherwise idle. Open Surrealist metrics/logs for the run window. Start with
   the cheap smoke, then 100k, 300k, and 1M in ascending order.
7. After the run, preserve results and any dashboard export, then **pause** the instance manually.
   Delete only after deciding the loaded corpus and Cloud evidence are no longer needed.

## Running

Install Python 3.11+ and `uv`, then:

```bash
uv sync --extra dev

# No Cloud connection: validates config, builds deterministic data/truth, prints/records estimate
uv run python scripts/run.py --config configs/cloud-smoke.yaml \
  --engine surrealdb_cloud --out results/cloud-smoke-dry --dry-run

# First real credential/adapter validation
uv run python scripts/run.py --config configs/cloud-smoke.yaml \
  --engine surrealdb_cloud --out results/cloud-smoke --yes-i-accept-cost

# Full ladder; explicit resume skips every cell already having cell_complete
uv run python scripts/run.py --config configs/cloud-ladder.yaml \
  --engine surrealdb_cloud --out results/cloud-ladder --yes-i-accept-cost --resume

# Central standalone question
uv run python scripts/run.py --config configs/cloud-1m-probe.yaml \
  --engine surrealdb_cloud --out results/cloud-1m --yes-i-accept-cost --resume

uv run python scripts/report.py --results results/cloud-ladder \
  --compare /path/to/self-hosted-results
```

The estimate includes the declared tier/rate, estimated minutes per cell, cell count, and total.
Above the configured threshold, either `--yes-i-accept-cost` or
`cloud.cost.acknowledged: true` is mandatory. Per-cell and whole-run wall clocks are hard budgets;
on exhaustion, the runner records a completed failure result and stops scheduling paid cells.
Completed cells are skipped only with explicit `--resume`. `--dry-run` never reads credentials or
connects, but does generate/reuse data and exact ground truth.

## Fair battery and load path

Cloud uses the same deterministic corpus, schema, HNSW and FULLTEXT definitions, `<|K,EF|>` KNN,
tenant predicates, one-statement hybrid RRF, and EXPLAIN gates as local SurrealDB. The managed
request ceiling cannot be configured. Preflight grows read-only padded requests until rejection,
keeps an 80% margin, and the loader halves row batches if a server-size error still occurs. Actual
maximum rows/bytes and every adaptation are recorded. Cloud load is sequential to make retries and
request shape unambiguous; that is a throughput divergence, not a retrieval divergence.

`measurement_state: steady` is only partially achievable: the Cloud adapter performs a settle,
health probes, and a discarded full warm-up pass, but records that restart, direct quiescence,
ANALYZE, and maintenance-worker inspection were skipped. Fresh Cloud runs likewise cannot perform
the reference harness’s controlled cold restarts.

Local configurations remain supported and `configs/smoke.yaml --engine all` remains the regression
gate. `backend-matrix.yaml`, `backends-transport-smoke.yaml`, `cap-probe.yaml`,
`transport-matrix.yaml`, and the local steady configs are local-only: they depend on self-hosted
storage backends, OS memory caps, or lifecycle control and have no Cloud meaning.

Read [FAIRNESS.md](FAIRNESS.md) before comparing Cloud and local plots.

## Investigation verdict

Bounded public-source review on 2026-07-21 covered current Cloud docs/pricing, the SurrealDB GitHub
organisation and SDK surfaces, and Surrealist source at commit
`a0f4480f99f04b49808b15208819eeee70c07b40`. Surrealist visibly calls an internal Cloud API for
deploy, resize, compute-unit changes, deletion, metrics, and logs. Its client uses an interactive
Cloud session bearer token. No public OpenAPI specification, supported API-key management auth,
versioned management SDK, or documented automation contract was found. The public docs direct
operators to the dashboard/Surrealist for lifecycle operations. Therefore there is no lifecycle
module in this repo; binding to browser-internal paths would be unsupported and unsafe.

Sources: [Cloud instance management](https://surrealdb.com/docs/manage/cloud/instance-management),
[Cloud architecture](https://surrealdb.com/docs/manage/cloud/architecture),
[Cloud pricing](https://surrealdb.com/cloud), and
[Surrealist source](https://github.com/surrealdb/surrealist).
