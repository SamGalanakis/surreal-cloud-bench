# Draft: SurrealDB Cloud support escalation

**Status: DRAFT, NOT SENT.** Fill the bracketed values from the run records and confirm the
control results before sending. Do not send while any claim below is still unverified.

---

## Summary

A SurrealDB Cloud instance repeatedly becomes unavailable and restarts during bulk ingestion,
well below its provisioned memory and compute. We would like the server-side exit reason.

**Instance:** `[instance id]`, organisation `[org]`, plan `Start`, type `4xlarge`
(16 vCPU / 64 GB RAM), single node, 256 GB storage, AWS eu-west-1, SurrealDB 3.2.1.

**Workload:** insert 1,000,000 rows into a SCHEMAFULL table. Each row is `source_id: int`,
`tenant: string`, `embedding: array<float, 1024>`. Raw corpus ≈ 4.2 GB as float32.

```surql
DEFINE TABLE item SCHEMAFULL;
DEFINE FIELD source_id ON item TYPE int;
DEFINE FIELD tenant    ON item TYPE string;
DEFINE FIELD embedding ON item TYPE array<float, 1024>;
DEFINE INDEX item_tenant_idx        ON item FIELDS tenant;
DEFINE INDEX item_embedding_hnsw_idx ON item FIELDS embedding
    HNSW DIMENSION 1024 TYPE F32 DIST COSINE;
```

Inserts use the documented bulk form: `INSERT INTO item [ {...}, ... ] RETURN NONE;`, byte-bounded
batches, over the WebSocket RPC endpoint.

## What happens

Every attempt ends with the instance becoming unavailable and then restarting. Customer-visible
symptoms are HTTP 503 from the ingress, or `sent 1011 (internal error) keepalive ping timeout;
no close frame received` on WebSocket, with the session invalidated. After one attempt the ingress
returned `upstream connect error or disconnect/reset before headers` for a period before the
instance returned.

| # | index | insert form | transport | body size | died at | elapsed | UTC start / failure |
|---|---|---|---|---|---|---|---|
| 1 | HNSW | array + `RETURN NONE` | HTTP, 6 concurrent | ~6.7 MB | 18,875 rows | ~2 min | `[...]` |
| 2 | HNSW | array + `RETURN NONE` | WebSocket, 1 conn | ~6.7 MB | 114,600 rows | 8 min 32 s | `[...]` |
| 3 | HNSW | array + `RETURN NONE` | WebSocket, 1 conn | ~512 KB | 83,896 rows | 8 min 52 s | `[...]` |
| 4 | none | array + `RETURN NONE` | HTTP, 1 conn | ~0.9 MB | `[control result]` | `[...]` | `[...]` |

Varying request body size by 13× did not change the outcome or materially change time to failure.
Concurrency brought failure forward but is not required for it. Attempt 4 is a control isolating
the vector index.

## The part we cannot explain

At the point of failure the Surrealist dashboard showed approximately **8 GB of 64 GB memory** and
**1.5–2 of 16 vCPU**. The instance appears to fail at roughly an eighth of its provisioned memory
and a tenth of its provisioned compute.

We cannot tell from outside whether the process exceeded a memory limit between metric samples,
panicked, or was terminated by a health check.

## Questions

1. What was the process exit code and signal for each restart, and is there a panic log or
   backtrace?
2. Was there a kernel or cgroup OOM event? What is the **effective** memory limit for a `4xlarge`
   instance, as opposed to the advertised 64 GB?
3. What does the dashboard "Memory usage" series actually measure — process RSS
   (`surrealdb_process_memory_bytes`), container working set, or something else — and at what
   sampling interval?
4. Did a health check decide the instance was unhealthy, and what is the restart policy?
5. Is this a known issue? It resembles open reports
   [#7424](https://github.com/surrealdb/surrealdb/issues/7424) (3.2.0, 11,845 × 768-d HNSW
   vectors, RSS 3.53 GiB, cgroup OOM) and
   [#7430](https://github.com/surrealdb/surrealdb/issues/7430) (3.2.1, 547 MB data, RSS 27.6 GB,
   host OOM), and the class of defect addressed by
   [#6871](https://github.com/surrealdb/surrealdb/pull/6871) and
   [#6878](https://github.com/surrealdb/surrealdb/pull/6878).
6. Are `SURREAL_HNSW_CACHE_SIZE`, the storage cache, and `SURREAL_INDEXING_BATCH_SIZE`
   configurable on Cloud? The FAQ states customers cannot set server environment variables.
7. Is the `DEFER` clause for `DEFINE INDEX` supported on your exact 3.2.1 Cloud build? It is in
   current documentation but absent from the public v3.2.0 `DEFINE INDEX` source.
8. What is the supported ingestion path for a corpus of this size, and is there a documented
   capacity guideline for HNSW row count against dimension and instance size?

## What we are asking for

A root-cause explanation, and either a supported configuration that ingests 1M × 1024-dim vectors
on a single Cloud instance, or confirmation that this size is outside the product's current
capability so that we can plan accordingly.

## Attachments to include

- Dashboard exports for memory, compute, and network across each failure window
- Full client-side logs with UTC timestamps, HTTP status codes and request IDs, and WebSocket
  close codes
- The synthetic-data reproducer and schema DDL
- Acknowledged row counts and durable counts verified after each restart
