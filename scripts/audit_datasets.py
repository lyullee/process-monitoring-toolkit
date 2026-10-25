"""Audit local originals and publish aggregate observations, never raw rows."""

from pathlib import Path
import json
import numpy as np
from process_monitoring.datasets import (
    load_hydraulic,
    load_metropt3,
    load_gas_turbine,
    load_water_treatment,
    load_ai4i,
    load_secom,
)

ROOT = Path(__file__).resolve().parents[1]
loaders = {
    "hydraulic": load_hydraulic,
    "metropt3": load_metropt3,
    "gas_turbine": load_gas_turbine,
    "water_treatment": load_water_treatment,
    "ai4i": load_ai4i,
    "secom": load_secom,
}
records = []
catalog = []
for name, loader in loaders.items():
    manifest = json.loads(
        (ROOT / "data/raw" / name / "manifest.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (ROOT / "data/evidence" / name / "metadata.json").read_text(encoding="utf-8")
    )["data"]
    catalog.append(
        {
            "id": name,
            "title": metadata["name"],
            "creators": metadata["creators"],
            "doi": metadata["dataset_doi"],
            "source": manifest["source"],
            "download_url": manifest["download_url"],
            "license": "CC-BY-4.0",
            "license_url": manifest["license_url"],
            "sha256": manifest["sha256"],
            "bytes": manifest["bytes"],
            "retrieved_at_utc": manifest["retrieved_at_utc"],
            "raw_data_in_code_release": False,
        }
    )
    try:
        dataset = loader(ROOT / "data/raw")
        b = dataset.batch
        record = {
            "id": name,
            "rows": len(b.time_s),
            "features": b.values.shape[1],
            "missing_values": int((~b.valid).sum()),
            "complete_rows": int(b.valid.all(axis=1).sum()),
            "constant_observed_columns": int(
                sum(
                    np.ptp(b.values[b.valid[:, i], i]) == 0
                    for i in range(b.values.shape[1])
                    if b.valid[:, i].any()
                )
            ),
            "labels": None
            if dataset.labels is None
            else {
                str(v): int((dataset.labels == v).sum())
                for v in np.unique(dataset.labels)
            },
            "metadata": {
                k: v for k, v in dataset.metadata.items() if k != "original_row_order"
            },
            "status": "loaded",
        }
    except Exception as error:
        record = {
            "id": name,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
    records.append(record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
(ROOT / "research/dataset_audit.json").write_text(
    json.dumps(
        {"schema": "process-monitoring.dataset-audit.v1", "datasets": records},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
(ROOT / "research/datasets.json").write_text(
    json.dumps(
        {"schema": "process-monitoring.dataset-catalog.v1", "datasets": catalog},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
# Keep the combined manifest consistent with per-dataset, metadata-corrected records.
all_manifests = [
    json.loads((ROOT / "data/raw" / name / "manifest.json").read_text(encoding="utf-8"))
    for name in loaders
]
(ROOT / "research/acquisition_manifest.json").write_text(
    json.dumps(
        {"schema": "process-monitoring.acquisition.v1", "datasets": all_manifests},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
