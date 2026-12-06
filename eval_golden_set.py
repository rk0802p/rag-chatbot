"""
Synthetic Development Smoke Corpus (Project Nebula, 12 pages / 50 questions).

NOTE: Author-written synthetic smoke test only. For real-corpus evaluation,
see eval/corpus/MANIFEST.json, eval/questions.jsonl, and eval/run_eval.py.
"""

from typing import List, Dict, Any
import pymupdf


def create_multi_chunk_corpus_pdf() -> bytes:
    """
    Creates a 12-page technical engineering manual (~36-45 chunks at 800-char chunking)
    with overlapping terminology, error codes, SKUs, config flags, acronyms,
    and distractor sections so Recall@5 and MRR meaningfully discriminate retrievers.
    """
    pages_content = [
        # Page 1: Cluster Architecture & Hardware SKUs
        (
            "1. Cluster Architecture & Certified Hardware SKUs\n"
            "Project Nebula v2.4.1-rc3 is a globally distributed stream processing engine designed for "
            "low-latency event ingestion and stateful windowing across multi-region cloud deployments.\n\n"
            "1.1 Compute & Memory Node Profiles\n"
            "Standard compute nodes require dual-socket EPYC processors, minimum 64GB DDR5 ECC memory, "
            "and dual 100GbE NICs configured with BGP-EVPN anycast routing for ingress load balancing. "
            "High-memory stateful nodes use SKU-NEB-512M with 512GB DDR5-4800 RAM for large RocksDB state.\n\n"
            "1.2 NVMe Storage & PCIe Gen5 Hardware\n"
            "Primary write-ahead log (WAL) tiers must use enterprise NVME-PM9A3-3840 drives over PCIe-Gen5-x16 "
            "lanes to sustain 1.2M QPS. Cold archival tiers use SKU-NEB-800G object-store gateways rather than "
            "local flash to keep per-terabyte storage costs predictable."
        ),
        # Page 2: Storage Engine, LSM & Compaction
        (
            "2. Storage Subsystem & LSM Compaction\n"
            "Nebula replaces traditional B-Tree indexes with a custom Log-Structured Merge-tree (LSM) engine. "
            "B-Trees are explicitly disabled in production builds because random-write amplification degrades NVMe endurance.\n\n"
            "2.1 Leveled Compaction & Tombstone Purging\n"
            "Leveled compaction periodically merges sorted string tables (SSTables) across tiers and purges "
            "expired deletion markers so obsolete records do not exhaust disk capacity. Background compaction "
            "concurrency is governed by the max_compaction_threads=12 flag.\n\n"
            "2.2 Compression & Checksums\n"
            "Hot SSTable blocks use LZ4-HC for fast decompression under 80 microseconds, while cold L3+ levels "
            "use ZSTD-D9 dictionary compression achieving a 3.4x space reduction. Every 4KB data block is "
            "protected by a hardware-accelerated CRC32C checksum verified on read."
        ),
        # Page 3: Write-Ahead Log (WAL) & Durability Flags
        (
            "3. Write-Ahead Log (WAL) & Durability Configuration\n"
            "All incoming mutations are appended sequentially to the Write-Ahead Log before acknowledgment "
            "to guarantee crash consistency across sudden power-loss events.\n\n"
            "3.1 Group Commit & Sync Intervals\n"
            "By default, fsync batching is controlled by --wal-sync-interval-ms=25, bounding uncommitted "
            "buffer exposure while maintaining sub-5ms p99 write latency. Setting --wal-sync-mode=strict "
            "forces synchronous fdatasync per batch at a 38% throughput penalty.\n\n"
            "3.2 WAL Segment Rotation & Error Handling\n"
            "WAL segments rotate at 256MB boundaries. If a segment header fails CRC32C validation during "
            "recovery, the node halts startup and emits error code ERR_WAL_304 requiring manual replay "
            "from the latest clean checkpoint."
        ),
        # Page 4: Distributed Consensus & Multi-Raft
        (
            "4. Distributed Consensus & Multi-Raft Replication\n"
            "Partition state replication relies on a sharded Multi-Raft consensus group per 64GB virtual "
            "shard, separating metadata coordination from data-plane log shipping.\n\n"
            "4.1 Heartbeats, Leader Election & Failover\n"
            "Raft heartbeats fire every 150ms. When a shard leader stops responding to three consecutive "
            "health probes, followers initiate a randomized pre-vote election and promote a new leader "
            "within 500ms without dropping active client connections.\n\n"
            "4.2 Split-Brain & Term Conflicts\n"
            "Stale leaders attempting to append entries with an outdated Raft term are immediately fenced "
            "and receive ERR_RAFT_409 (Stale Term Rejected). Operators can inspect fenced shards via "
            "nebula-admin raft status --verbose."
        ),
        # Page 5: Network Transport, Security & Authentication
        (
            "5. Network Security, Transport Encryption & Access Control\n"
            "All inter-node RPC traffic and external client connections are strictly encrypted in transit "
            "to satisfy zero-trust enterprise compliance.\n\n"
            "5.1 Ingress Authentication & Policy Enforcement\n"
            "Mutual TLS (TLS 1.3 with FIPS-140-3 validated cipher suites) and role-based access control "
            "rules are enforced at the edge proxy so unauthenticated callers are rejected before reaching "
            "the query planner. Service tokens are signed with HMAC-SHA256-96.\n\n"
            "5.2 Low-Latency Transport Protocols\n"
            "Cross-datacenter replication supports QUIC-0RTT session resumption to eliminate TCP handshake "
            "overhead over high-BDP WAN links, while intra-rack storage traffic uses gRPC v1.62 over HTTP/2."
        ),
        # Page 6: Query Engine, Vector & Hybrid Indexing
        (
            "6. Query Planner & Analytical Indexing\n"
            "Nebula includes an embedded analytical query engine supporting SQL window functions and "
            "approximate nearest-neighbor (ANN) vector filtering on streaming event payloads.\n\n"
            "6.1 HNSW Vector Index & Quantization\n"
            "High-dimensional embeddings are indexed using Hierarchical Navigable Small World (HNSW) graphs "
            "with ef_construction=200 and M=16. Scalar INT8 quantization reduces resident memory footprint "
            "by 72% with under 1.5% recall degradation.\n\n"
            "6.2 MVCC Snapshot Isolation\n"
            "Analytical reads execute against point-in-time Multi-Version Concurrency Control (MVCC) "
            "snapshots so long-running scans never block concurrent streaming writes or trigger lock contention."
        ),
        # Page 7: Error Codes & Troubleshooting Runbook
        (
            "7. Production Error Codes & Troubleshooting Matrix\n"
            "This section catalogs critical runtime error codes distinct from storage WAL (ERR_WAL_304) "
            "and Raft term fencing (ERR_RAFT_409) errors.\n\n"
            "7.1 Memory Pressure & Container Eviction\n"
            "Error OOM-KILL-137 indicates the Linux kernel cgroup killer terminated a worker exceeding its "
            "memory limit, typically caused by unbounded stateful join windows. Error E-9012 signals "
            "backpressure queue saturation when downstream sinks stall for over 30 seconds.\n\n"
            "7.2 Gateway Throttling & Trace Correlation\n"
            "Rate-limited clients receive HTTP 503-B with a Retry-After header. Every rejected request logs "
            "the X-Nebula-Trace-ID header for end-to-end distributed tracing correlation."
        ),
        # Page 8: Disaster Recovery, Backups & SLAs
        (
            "8. Operational Runbook, Backups & Disaster Recovery\n"
            "Production clusters follow automated backup and cross-availability-zone recovery policies "
            "audited quarterly.\n\n"
            "8.1 Recovery Objectives (RTO / RPO)\n"
            "The platform commits to a Recovery Time Objective (RTO) under 15 minutes for full regional "
            "restoration and a Recovery Point Objective (RPO) bounded to under 30 seconds of data loss "
            "via asynchronous cross-region WAL shipping.\n\n"
            "8.2 Nightly Snapshots & Vulnerability Patching\n"
            "Incremental object-store snapshots execute nightly at 02:00 UTC. Critical security patches "
            "such as CVE-2025-44102 (libzstd buffer over-read) are rolled out via zero-downtime canary "
            "upgrades one availability zone at a time."
        ),
        # Page 9: Observability, Metrics & Alerting
        (
            "9. Observability, Telemetry & SNMP Integration\n"
            "Every Nebula broker exposes Prometheus /metrics endpoints on port 9102 and forwards "
            "structured JSON audit logs to centralized SIEM collectors.\n\n"
            "9.1 Hardware & Legacy Monitoring\n"
            "Data-center rack switches and out-of-band BMC controllers poll chassis health using "
            "SNMPv3-AES128 under enterprise OID 1.3.6.1.4.1.9999 for thermal and fan-speed alerts.\n\n"
            "9.2 Latency Histograms & Tail Alerts\n"
            "SLO burn-rate alerts fire when p99 end-to-end ingestion latency exceeds 4.8ms for five "
            "consecutive 1-minute windows, or when compaction pending bytes surpass 40GB per node."
        ),
        # Page 10: Streaming Connectors & Schema Registry
        (
            "10. Streaming Connectors & Schema Evolution\n"
            "Nebula natively ingests from Kafka, Pulsar, and NATS JetStream using exactly-once two-phase "
            "commit (2PC) sink protocols.\n\n"
            "10.1 Schema Registry & Compatibility Modes\n"
            "Protobuf and Avro payloads are validated against the built-in Schema Registry configured "
            "with BACKWARD_TRANSITIVE compatibility so older consumers can decode newly added fields "
            "without breaking pipeline deserialization.\n\n"
            "10.2 Dead-Letter Queue (DLQ) Routing\n"
            "Malformed records failing schema validation are diverted to topic nebula.dlq.v1 with "
            "original partition offset metadata rather than halting stream progress."
        ),
        # Page 11: Multi-Tenancy, Quotas & Billing Metering
        (
            "11. Multi-Tenancy, Resource Quotas & Chargeback Metering\n"
            "Shared clusters isolate tenant workloads using hierarchical token-bucket rate limiters "
            "and dedicated cgroup CPU shares.\n\n"
            "11.1 Tenant Quota Enforcement\n"
            "Each namespace is capped at 50,000 events/sec burst and 2TB hot NVMe retention by default. "
            "Exceeding tenant ingress quotas triggers soft throttling before emitting HTTP 503-B.\n\n"
            "11.2 Usage Metering & Audit Exports\n"
            "Hourly metering records aggregate CPU-seconds, compressed GiB-hours, and cross-AZ egress "
            "bytes into signed Parquet billing ledgers exported to S3."
        ),
        # Page 12: Deployment Topologies & Upgrade Lifecycle
        (
            "12. Kubernetes Operator & Rolling Upgrade Lifecycle\n"
            "The Nebula Kubernetes Operator (nebula-k8s-op v1.9) automates StatefulSet provisioning, "
            "persistent volume claims, and shard rebalancing.\n\n"
            "12.1 Zero-Downtime Rolling Restarts\n"
            "Before terminating a pod, the operator drains active Raft leadership to healthy peers, "
            "flushes memtables to L0 SSTables, and verifies green cluster quorum health.\n\n"
            "12.2 Air-Gapped & Sovereign Deployments\n"
            "Air-gapped environments mirror signed OCI container digests into private registries and "
            "disable external telemetry beacons via --telemetry-enabled=false."
        ),
    ]

    doc = pymupdf.open()
    for page_text in pages_content:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), page_text, fontsize=10)

    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


def get_golden_50_questions() -> List[Dict[str, Any]]:
    """
    Returns 50 golden evaluation questions with ground-truth anchor substrings
    so evaluation verifies exact chunk-level retrieval (not just coarse page match).

    Categories:
      - exact_term (18): error codes, SKUs, config flags, versions, OIDs, acronyms
      - semantic (17): paraphrased / conceptual queries with minimal keyword overlap
      - mixed (15): domain concepts combined with specific parameters
    """
    return [
        # --- Exact-Term / Code / SKU / Flag Queries (18) ---
        {
            "id": "GQ-01",
            "category": "exact_term",
            "query": "What is SKU-NEB-512M used for?",
            "expected_anchor": "SKU-NEB-512M",
        },
        {
            "id": "GQ-02",
            "category": "exact_term",
            "query": "Which drive model is required for the primary WAL tier NVME-PM9A3-3840?",
            "expected_anchor": "NVME-PM9A3-3840",
        },
        {
            "id": "GQ-03",
            "category": "exact_term",
            "query": "What is SKU-NEB-800G used for in storage?",
            "expected_anchor": "SKU-NEB-800G",
        },
        {
            "id": "GQ-04",
            "category": "exact_term",
            "query": "What does max_compaction_threads=12 control?",
            "expected_anchor": "max_compaction_threads=12",
        },
        {
            "id": "GQ-05",
            "category": "exact_term",
            "query": "What is the purpose of ZSTD-D9 in the storage subsystem?",
            "expected_anchor": "ZSTD-D9",
        },
        {
            "id": "GQ-06",
            "category": "exact_term",
            "query": "What does --wal-sync-interval-ms=25 configure?",
            "expected_anchor": "--wal-sync-interval-ms=25",
        },
        {
            "id": "GQ-07",
            "category": "exact_term",
            "query": "What throughput penalty occurs when --wal-sync-mode=strict is enabled?",
            "expected_anchor": "--wal-sync-mode=strict",
        },
        {
            "id": "GQ-08",
            "category": "exact_term",
            "query": "What causes error code ERR_WAL_304 during node startup?",
            "expected_anchor": "ERR_WAL_304",
        },
        {
            "id": "GQ-09",
            "category": "exact_term",
            "query": "What does ERR_RAFT_409 mean when returned to a leader?",
            "expected_anchor": "ERR_RAFT_409",
        },
        {
            "id": "GQ-10",
            "category": "exact_term",
            "query": "How are service tokens signed with HMAC-SHA256-96?",
            "expected_anchor": "HMAC-SHA256-96",
        },
        {
            "id": "GQ-11",
            "category": "exact_term",
            "query": "Where is QUIC-0RTT used in network transport?",
            "expected_anchor": "QUIC-0RTT",
        },
        {
            "id": "GQ-12",
            "category": "exact_term",
            "query": "What triggers OOM-KILL-137 in production?",
            "expected_anchor": "OOM-KILL-137",
        },
        {
            "id": "GQ-13",
            "category": "exact_term",
            "query": "When does error E-9012 occur?",
            "expected_anchor": "E-9012",
        },
        {
            "id": "GQ-14",
            "category": "exact_term",
            "query": "What is logged via the X-Nebula-Trace-ID header?",
            "expected_anchor": "X-Nebula-Trace-ID",
        },
        {
            "id": "GQ-15",
            "category": "exact_term",
            "query": "How was CVE-2025-44102 mitigated in Nebula?",
            "expected_anchor": "CVE-2025-44102",
        },
        {
            "id": "GQ-16",
            "category": "exact_term",
            "query": "What does enterprise OID 1.3.6.1.4.1.9999 monitor?",
            "expected_anchor": "1.3.6.1.4.1.9999",
        },
        {
            "id": "GQ-17",
            "category": "exact_term",
            "query": "What is the role of BACKWARD_TRANSITIVE in the schema registry?",
            "expected_anchor": "BACKWARD_TRANSITIVE",
        },
        {
            "id": "GQ-18",
            "category": "exact_term",
            "query": "What does --telemetry-enabled=false do in air-gapped deployments?",
            "expected_anchor": "--telemetry-enabled=false",
        },

        # --- Semantic / Paraphrased Queries (17) ---
        {
            "id": "GQ-19",
            "category": "semantic",
            "query": "What mechanism prevents obsolete deletion markers from filling up disk space?",
            "expected_anchor": "deletion markers",
        },
        {
            "id": "GQ-20",
            "category": "semantic",
            "query": "Why are traditional B-Tree data structures forbidden on flash drives?",
            "expected_anchor": "random-write amplification",
        },
        {
            "id": "GQ-21",
            "category": "semantic",
            "query": "How does the cluster recover when a shard coordinator stops answering health checks?",
            "expected_anchor": "pre-vote election",
        },
        {
            "id": "GQ-22",
            "category": "semantic",
            "query": "How are unauthorized callers blocked before reaching the query planner?",
            "expected_anchor": "unauthenticated callers are rejected",
        },
        {
            "id": "GQ-23",
            "category": "semantic",
            "query": "How does the system shrink vector index RAM usage without losing much accuracy?",
            "expected_anchor": "INT8 quantization",
        },
        {
            "id": "GQ-24",
            "category": "semantic",
            "query": "Why do long analytical queries never stall concurrent incoming writes?",
            "expected_anchor": "Multi-Version Concurrency Control",
        },
        {
            "id": "GQ-25",
            "category": "semantic",
            "query": "How are corrupted records handled without stopping the entire streaming pipeline?",
            "expected_anchor": "nebula.dlq.v1",
        },
        {
            "id": "GQ-26",
            "category": "semantic",
            "query": "What happens to active shard leadership right before a Kubernetes pod shuts down?",
            "expected_anchor": "drains active Raft leadership",
        },
        {
            "id": "GQ-27",
            "category": "semantic",
            "query": "How are neighboring tenant workloads prevented from starving each other on shared hardware?",
            "expected_anchor": "token-bucket rate limiters",
        },
        {
            "id": "GQ-28",
            "category": "semantic",
            "query": "How does the engine ensure incoming writes survive a sudden power outage?",
            "expected_anchor": "sudden power-loss events",
        },
        {
            "id": "GQ-29",
            "category": "semantic",
            "query": "How do WAN links avoid repeated connection handshake delays during cross-region sync?",
            "expected_anchor": "eliminate TCP handshake",
        },
        {
            "id": "GQ-30",
            "category": "semantic",
            "query": "What happens when a rogue old leader tries to write entries after losing quorum?",
            "expected_anchor": "immediately fenced",
        },
        {
            "id": "GQ-31",
            "category": "semantic",
            "query": "How are 4KB storage blocks checked for silent bit-rot or corruption on read?",
            "expected_anchor": "CRC32C checksum",
        },
        {
            "id": "GQ-32",
            "category": "semantic",
            "query": "How are usage charges tracked and exported for internal customer billing?",
            "expected_anchor": "Parquet billing ledgers",
        },
        {
            "id": "GQ-33",
            "category": "semantic",
            "query": "How are security patches deployed without interrupting live cluster traffic?",
            "expected_anchor": "zero-downtime canary",
        },
        {
            "id": "GQ-34",
            "category": "semantic",
            "query": "What alerts fire when tail latency violates service level objectives?",
            "expected_anchor": "SLO burn-rate alerts",
        },
        {
            "id": "GQ-35",
            "category": "semantic",
            "query": "How are container images distributed in isolated environments without internet access?",
            "expected_anchor": "Air-gapped environments",
        },

        # --- Mixed / Parameter + Concept Queries (15) ---
        {
            "id": "GQ-36",
            "category": "mixed",
            "query": "What is the minimum DDR5 memory and NIC speed for standard compute nodes?",
            "expected_anchor": "100GbE NICs",
        },
        {
            "id": "GQ-37",
            "category": "mixed",
            "query": "Which routing protocol is configured on the ingress 100GbE network interfaces?",
            "expected_anchor": "BGP-EVPN",
        },
        {
            "id": "GQ-38",
            "category": "mixed",
            "query": "What decompression latency does LZ4-HC achieve on hot SSTable blocks?",
            "expected_anchor": "under 80 microseconds",
        },
        {
            "id": "GQ-39",
            "category": "mixed",
            "query": "At what file size do Write-Ahead Log segments rotate?",
            "expected_anchor": "256MB boundaries",
        },
        {
            "id": "GQ-40",
            "category": "mixed",
            "query": "What is the Raft heartbeat interval and target failover time?",
            "expected_anchor": "150ms",
        },
        {
            "id": "GQ-41",
            "category": "mixed",
            "query": "Which TLS version and compliance standard protect inter-node RPC traffic?",
            "expected_anchor": "FIPS-140-3",
        },
        {
            "id": "GQ-42",
            "category": "mixed",
            "query": "What protocol and version carry intra-rack storage traffic?",
            "expected_anchor": "gRPC v1.62",
        },
        {
            "id": "GQ-43",
            "category": "mixed",
            "query": "What HNSW parameters ef_construction and M are used for vector indexing?",
            "expected_anchor": "ef_construction=200",
        },
        {
            "id": "GQ-44",
            "category": "mixed",
            "query": "What HTTP status code and header are returned to rate-limited clients?",
            "expected_anchor": "Retry-After",
        },
        {
            "id": "GQ-45",
            "category": "mixed",
            "query": "What are the RTO and RPO disaster recovery targets in minutes and seconds?",
            "expected_anchor": "under 15 minutes",
        },
        {
            "id": "GQ-46",
            "category": "mixed",
            "query": "At what UTC time do nightly incremental object-store snapshots run?",
            "expected_anchor": "02:00 UTC",
        },
        {
            "id": "GQ-47",
            "category": "mixed",
            "query": "On which port do Nebula brokers expose Prometheus metrics?",
            "expected_anchor": "port 9102",
        },
        {
            "id": "GQ-48",
            "category": "mixed",
            "query": "Which messaging systems are supported with exactly-once two-phase commit?",
            "expected_anchor": "NATS JetStream",
        },
        {
            "id": "GQ-49",
            "category": "mixed",
            "query": "What are the default per-namespace burst rate and hot NVMe retention quotas?",
            "expected_anchor": "50,000 events/sec",
        },
        {
            "id": "GQ-50",
            "category": "mixed",
            "query": "Which version of the Kubernetes Operator automates StatefulSet provisioning?",
            "expected_anchor": "nebula-k8s-op v1.9",
        },
    ]
