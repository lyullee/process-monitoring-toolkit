"""Compare recorded hashes with actual committed or staged Git blob bytes."""

from __future__ import annotations
import argparse
import hashlib
import json
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check the reviewed index before committing",
    )
    args = parser.parse_args()
    reference = "" if args.staged else "HEAD"

    def blob(path):
        return subprocess.check_output(["git", "show", f"{reference}:{path}"])

    source = json.loads(blob("research/source_fingerprint.json"))["files"]
    documents = json.loads(blob("research/documentation_verification.json"))[
        "documents"
    ]
    dependencies = json.loads(blob("research/dependency_licenses.json"))[
        "distributions"
    ]
    notices = {
        entry["path"]: entry["sha256"]
        for dependency in dependencies
        for entry in dependency["retained_license_files"]
    }
    for category, records in [
        ("source", source),
        ("documentation", documents),
        ("notices", notices),
    ]:
        for path, expected in records.items():
            actual = hashlib.sha256(blob(path)).hexdigest()
            if actual != expected:
                raise ValueError(f"{category} hash differs from Git bytes: {path}")
    print(
        json.dumps(
            {
                "status": "passed",
                "reference": "index" if args.staged else "HEAD",
                "source_files": len(source),
                "documents": len(documents),
                "notices": len(notices),
            }
        )
    )


if __name__ == "__main__":
    main()
