# System Design

The MVP uses in-memory model registry and alert history. Production should persist model artifacts and metadata in PostgreSQL/object storage, register experiments in MLflow, compute scheduled drift snapshots and serve models behind versioned REST endpoints. Rollback is activation of a previously registered artifact.
