# Fairness and interpretation

This harness holds retrieval semantics constant where the managed boundary permits it and records
every forced difference. A Cloud-versus-local result is evidence about the tested service/tier and
client path—not a controlled attribution to SurrealDB query code, storage, hardware, or memory.

## Held constant

- Seeded vectors, tenant assignment, text corpus, aligned queries, and exact eligible-subset truth.
- Scale, dimensions, selectivities (`100%`, `10%`, `1%`, `0.1%`), `K=10`, and EF (`40`, `64`).
- SurrealQL schema and index definitions.
- Vector predicate `embedding <|K,EF|> $vec` with the tenant predicate in the same statement.
- BM25 query and single-statement vector/text `search::rrf` hybrid query.
- Conservative named-index checks against `EXPLAIN`, with missing gates reported rather than hidden.
- Full per-query latency, recall/nDCG, result count, underfill, and raw source IDs.

## Forced differences

| Area | Self-hosted reference | Cloud harness | Consequence |
|---|---|---|---|
| Transport default | HTTP | WebSocket | Compare HTTP/WS controls before attributing small latency deltas. |
| Load request shape | Four workers, ≤4 MiB requests, configurable server body limit | One worker, empirically discovered ceiling with 20% margin and row-halving fallback | Load throughput and load pressure are not directly comparable. Retrieval data/schema remain equal. |
| Storage/config | Known RocksDB/TiKV and server environment | Unknown managed storage/configuration | Do not attribute a Cloud outcome to one backend or server flag. |
| Memory | Process-tree RSS/PSS and OS-enforced cap | Not observable | Cloud errors/restarts are service evidence, not a byte-accurate OOM diagnosis. |
| Disk | Local datastore bytes | Not observable through DB endpoint | Do not compare storage amplification. |
| Lifecycle | Start/stop and cold restart controlled | Operator-owned; harness closes sessions only | Cold-open and full steady-state parity are impossible. |
| Steady state | RSS/disk quiescence, restart, warm-up; PostgreSQL ANALYZE/autovacuum checks | Timed settle, health checks, discarded warm-up; skipped steps recorded | A Cloud “steady” label is partial and must not be treated as identical. |
| Hardware | Host CPU/RAM known | Operator-declared tier only | vCPU/RAM are claims copied from the selected tier, not measured allocation. |
| Neighbours | Dedicated test host | Multi-tenancy/noisy-neighbour policy unknown | Variance may be platform scheduling rather than query behavior. |
| Network | Usually loopback | WAN/TLS and region distance | Absolute latency includes network and TLS. Run client in the declared region. |
| Failure signal | Process death/OOM/cap | Error, timeout, reset/refusal, auth, session loss, recovery, row integrity | A reset plus re-auth is restart-consistent, but not proof of OOM without vendor telemetry. |

## What may be concluded

- Whether the tested battery completed for the exact declared tier, region, node count, time, and
  configuration hash.
- Customer-visible latency, quality, underfill, failure distribution, recovery time, session loss,
  and post-failure data availability.
- Whether the managed service preserved an authenticated WebSocket session and served subsequent
  queries after a failure.
- Comparative user experience against the referenced self-hosted run, when both tiers/caps are
  visibly labelled and network/load caveats are retained.

## What may not be concluded

- That a Cloud failure was definitely an OOM, memory leak, process crash, or specific backend bug.
- Cloud process memory, storage amplification, internal restart count, CPU saturation, or cache size.
- That Cloud is intrinsically faster/slower than self-hosted hardware from one tier or run.
- That Scale node RAM aggregates into one query’s usable memory; a distributed query may be bounded
  per node, scheduled elsewhere, replicated, or governed by undisclosed limits.
- That no failure means the reference memory-growth mechanism is absent. The service may have more
  headroom, isolation, admission control, or transparent recovery.
- That an observed restart-consistent session loss identifies its root cause.

## Health and metric evidence

Each suite is bracketed by a liveness/version/database-info/row-count probe. Every failed query is
recorded once with its verbatim server/client error and normalized class; it is never silently
retried. Recovery probes do not rerun that query. The next scheduled query determines whether the
suite recovered. WS reconnection and re-authentication are explicitly recorded as session-loss
evidence. The result stream is append-only.

Surrealist’s public source contains control-plane queries for instance metrics and logs, while the
database endpoint itself exposes no CPU/RAM/process/restart series. Because no supported
machine-auth management contract was found, this harness does not call those internal endpoints.
If the operator exports dashboard metrics, treat them as a separate manually captured artifact with
its exact time range and metric definitions.

## Tier and cost fairness

The ladder declares Scale `4xlarge-scale`, three nodes, 16 vCPU/64 GiB per node and $3.071 per
node-hour ($9.213/hour compute) from the public pricing data observed on 2026-07-21. The smoke uses
Start `free`. These values are intentionally operator-editable because pricing and availability
change and are not retrieved by the runner. A run is invalid for quotation if YAML metadata does not
match the provisioned Surrealist instance.

Storage, backup, network transfer, taxes, discounts, idle provisioning time, and manual export time
are outside the compute-only estimate. Pause promptly; cost controls stop benchmark scheduling but
cannot pause a managed instance.

## Plan concern

The central question is useful, but the inference “Cloud completes, therefore the self-hosted memory
failure is fixed” would be wrong. Scale uses a different topology/storage system and may recover
transparently. Conversely, “Cloud resets, therefore it OOMed” is also too strong without control-plane
telemetry. The strongest report is the customer-visible outcome plus vendor-exported metrics/logs;
the harness deliberately preserves that distinction.
