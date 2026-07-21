# Managed-instance observations

Findings about SurrealDB Cloud itself, separate from the retrieval measurements the harness
produces. Recorded here because they affect how the results should be read, and because some of
them are not visible in the result JSONL at all.

Instance under test: `Start` / `4xlarge`, 16 vCPU, 64 GB RAM, single node, AWS eu-west-1,
SurrealDB 3.2.1, $2.409/hour.

## 1. Concurrent writers are not usable for bulk load

Six concurrent HTTP writers, each sending bodies near the empirically discovered 6.7 MB request
ceiling, killed the instance about two minutes into a 1M-row load, at roughly 18,875 rows. The
customer-visible signature was HTTP 503 from the ingress, followed by WebSocket session
invalidation (`sent 1011 (internal error) keepalive ping timeout`). The instance recovered on its
own and was healthy afterwards.

This is **not** evidence of the memory pathology this benchmark exists to investigate. At 18,875
rows of 1024-dim float32 the corpus is roughly 77 MB. It is a write-concurrency limit, and it is
a distinct finding.

It reproduces outside this project. A third-party report in SurrealDB's community Discord
(February 2026) describes inserting ~850K records into a SCHEMAFULL table with five indexes from
parallel workers against a Cloud `xlarge` instance, receiving `Internal error: receiving from an
empty and closed channel`, and concluding the instance could not handle that level of
parallelism. A SurrealDB representative responded that multiple WebSocket connections may help
only where the workload avoids serialisation conflicts, and confirmed there is **no server-side
tuning available for write-heavy workloads at this time**.

Our load has an inherent serialisation conflict — every row inserts into one HNSW index on one
table — so the suggested mitigation does not apply. Bulk loads here run sequentially.

## 2. The instance uses a small fraction of its provisioned compute

The Surrealist dashboard reports compute usage peaking near **1.5 of 16 vCPU** during sustained
load on the 4xlarge tier — roughly 9% of what is provisioned and billed.

The same third-party report above independently observed "CPU on SurrealDB instance barely
reaches 1 vCPU out of 4" on the smaller `xlarge` tier, so this is not specific to our workload or
our tier.

Two consequences. First, it explains why six concurrent writers yielded 2.9× rather than 6×:
write throughput is not compute-parallel. Second, it means vertical scaling may buy far less than
its price implies, which matters for any per-vCPU licensing or per-hour cost model. Whether query
execution is similarly single-threaded is a separate question this run should help answer.

## 3. Instance metrics exist, but only in the dashboard

The adapter records `metrics_available: false` and a note that no CPU/RAM/restart counters are
exposed. That is accurate for the **database endpoint**, which is the only interface the harness
is allowed to use, and there is no publicly documented management API to read metrics
programmatically (see README).

But the Surrealist dashboard does render memory usage, compute usage, and network ingress/egress
per instance. That is a real evidence channel, and it is the closest available substitute for the
process-tree RSS/PSS sampling that the self-hosted benchmark relies on.

Operators should export or screenshot the dashboard metrics for the run window and preserve them
alongside the result directory, recording the metric definitions and the exact time range. Do not
treat a dashboard reading as interchangeable with the self-hosted RSS numbers: the definitions are
undocumented, the sampling interval is unknown, and it is not clear whether the figure covers the
whole container or only the database process.

## 4. Load rates measured on this tier, at 1024 dimensions

| approach | rows/s | note |
|---|---|---|
| sequential, index maintained during load | 217–280 | the path used for real runs |
| `/import` bulk endpoint | 296 | requires `OPTION IMPORT;` first |
| bare load, then `DEFINE INDEX` afterwards | 93 effective | deferring the index build is *worse* |
| 6 concurrent writers | 631 | unsafe at corpus scale, see section 1 |

The bottleneck is server-side index insertion rather than transport, which is why the bulk import
endpoint barely helps. `/import` does correctly maintain the HNSW index despite `OPTION IMPORT`
disabling "field processing" — verified by KNN returning the query vector as its own nearest
neighbour and `EXPLAIN` showing `KnnScan` on the index.
