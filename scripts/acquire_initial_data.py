"""Acquire declared, attribution-licensed process data without executing archives."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_catalog = ROOT / "research/datasets.json"
PINNED = (
    {
        r["id"]: r["sha256"]
        for r in json.loads(_catalog.read_text(encoding="utf-8"))["datasets"]
    }
    if _catalog.exists()
    else {}
)
DATASETS = [
    (
        "hydraulic",
        447,
        "condition+monitoring+of+hydraulic+systems",
        "10.24432/C5CW21",
        "cycle_condition",
    ),
    (
        "metropt3",
        791,
        "metropt+3+dataset",
        "10.24432/C5VW3R",
        "reported_event_intervals",
    ),
    (
        "gas_turbine",
        551,
        "gas+turbine+co+and+nox+emission+data+set",
        "10.24432/C5WC95",
        "no_fault_labels",
    ),
    (
        "water_treatment",
        106,
        "water+treatment+plant",
        "10.24432/C5FS4C",
        "unlabeled_process",
    ),
    (
        "ai4i",
        601,
        "ai4i+2020+predictive+maintenance+dataset",
        "10.24432/C5HS5C",
        "synthetic_faults",
    ),
    ("secom", 179, "secom", "10.24432/C54305", "manufacturing_pass_fail"),
]


def get(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with (
            urllib.request.urlopen(
                urllib.request.Request(
                    url,
                    headers={"User-Agent": "process-monitoring-toolkit/0.1 research"},
                ),
                timeout=90,
            ) as response,
            temporary.open("wb") as stream,
        ):
            while block := response.read(1024 * 1024):
                stream.write(block)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(row):
    name, identifier, slug, doi, label_kind = row
    source = f"https://archive.ics.uci.edu/dataset/{identifier}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{identifier}/{slug}.zip"
    folder = ROOT / "data" / "raw" / name
    archive = folder / "source.zip"
    record = {
        "id": name,
        "uci_id": identifier,
        "source": source,
        "download_url": url,
        "doi": doi,
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "label_kind": label_kind,
        "redistribute_raw_in_code_release": False,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        cached = archive.exists()
        prior = folder / "manifest.json"
        if cached and prior.exists():
            old = json.loads(prior.read_text(encoding="utf-8"))
            record["verified_at_utc"] = record["retrieved_at_utc"]
            record["retrieved_at_utc"] = old.get(
                "retrieved_at_utc", record["retrieved_at_utc"]
            )
        if not archive.exists():
            get(url, archive)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if name in PINNED and digest != PINNED[name]:
            raise ValueError(
                "upstream/cached archive differs from the tracked source hash; retain it for review before changing the catalog"
            )
        record.update(
            bytes=archive.stat().st_size,
            sha256=digest,
        )
        with zipfile.ZipFile(archive) as z:
            if bad := z.testzip():
                raise ValueError(f"corrupt archive member: {bad}")
            record["members"] = [
                {"name": x.filename, "bytes": x.file_size} for x in z.infolist()
            ]
        evidence = ROOT / "data" / "evidence" / name
        if not (evidence / "landing.html").exists():
            get(source, evidence / "landing.html")
        if (
            b"creativecommons.org/licenses/by/4.0"
            not in (evidence / "landing.html").read_bytes()
        ):
            raise ValueError(
                "landing-page license assertion not found; review before use"
            )
        if not (evidence / "metadata.json").exists():
            get(
                f"https://archive.ics.uci.edu/api/dataset?id={identifier}",
                evidence / "metadata.json",
            )
        metadata = json.loads((evidence / "metadata.json").read_text(encoding="utf-8"))[
            "data"
        ]
        record["doi"] = metadata["dataset_doi"]
        record["metadata_sha256"] = hashlib.sha256(
            (evidence / "metadata.json").read_bytes()
        ).hexdigest()
        record["status"] = "downloaded_verified"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


if __name__ == "__main__":
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(acquire, DATASETS):
            results.append(result)
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in ["id", "status", "bytes", "error"]
                        if k in result
                    }
                ),
                flush=True,
            )
    catalog = ROOT / "research" / "acquisition_manifest.json"
    catalog.write_text(
        json.dumps(
            {"schema": "process-monitoring.acquisition.v1", "datasets": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
