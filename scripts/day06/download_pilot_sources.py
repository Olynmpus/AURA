#!/usr/bin/env python3
"""List or download a small, provenance-preserving Day 06 source pilot.

This script uses public Zenodo record metadata to resolve current file links.
It does not silently download the full WHAM or MUSAN archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEMAND_RECORD = "1227121"
SADIE_RECORD = "12092466"
DEFAULT_DEMAND_ENVIRONMENTS = ["DKITCHEN", "DWASHING", "DLIVING", "NFIELD"]
USER_AGENT = "AURA-Day06-Acquisition-Pilot/1.0 (research data inventory)"


def get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def record_files(record_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record = get_json(f"https://zenodo.org/api/records/{record_id}")
    return record, record.get("files", [])


def find_download_link(item: dict[str, Any]) -> str:
    links = item.get("links", {})
    return links.get("self") or links.get("download") or ""


def print_record_files(label: str, record: dict[str, Any], files: list[dict[str, Any]]) -> None:
    print(f"\n{label}: {record.get('metadata', {}).get('title', 'Unknown title')}")
    for item in sorted(files, key=lambda x: x.get("key", "")):
        size_mb = int(item.get("size", 0)) / (1024 * 1024)
        print(f"  {item.get('key', '?'):<34} {size_mb:>8.1f} MiB")


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_checksum: str = "") -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    if shutil.which("curl"):
        command = [
            "curl", "--fail", "--location", "--retry", "4",
            "--retry-delay", "2", "--continue-at", "-",
            "--output", str(temporary), url,
        ]
        subprocess.run(command, check=True)
    else:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)

    if expected_checksum.startswith("md5:"):
        expected = expected_checksum.split(":", 1)[1].lower()
        actual = md5_file(temporary)
        if actual != expected:
            raise RuntimeError(
                f"Checksum mismatch for {destination.name}: expected {expected}, got {actual}"
            )

    temporary.replace(destination)
    print(f"Downloaded and verified: {destination}")


def safe_extract(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (output_dir / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe archive path rejected: {member.filename}")
        archive.extractall(output_dir)
    print(f"Extracted: {zip_path.name} -> {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available pilot files and sizes")
    parser.add_argument(
        "--download-demand", nargs="*", metavar="ENV",
        help="Download selected DEMAND environments (defaults to a representative pilot)",
    )
    parser.add_argument(
        "--download-demand-doc", action="store_true",
        help="Download the small DEMAND.pdf recording/channel documentation",
    )
    parser.add_argument(
        "--allow-48k", action="store_true",
        help="Permit 48 kHz DEMAND archives when a 16 kHz archive is unavailable",
    )
    parser.add_argument(
        "--download-sadie-d1-hrir", action="store_true",
        help="Download the D1 KU100 dummy-head HRIR SOFA archive (legacy option)",
    )
    parser.add_argument(
        "--download-sadie-hrir", nargs="+", metavar="SUBJECT",
        help="Download selected SADIE II HRIR SOFA subjects, e.g. H10 D1 (not the full database)",
    )
    parser.add_argument("--delete-archives", action="store_true", help="Delete original ZIPs after verified extraction")
    parser.add_argument("--output", default="data/external")
    args = parser.parse_args()

    if not (
        args.list
        or args.download_demand is not None
        or args.download_demand_doc
        or args.download_sadie_d1_hrir
        or args.download_sadie_hrir is not None
    ):
        parser.error(
            "Specify --list, --download-demand, --download-demand-doc, "
            "--download-sadie-d1-hrir and/or --download-sadie-hrir"
        )

    output = Path(args.output)
    did_any = False

    if args.list or args.download_demand is not None or args.download_demand_doc:
        demand_record, demand_files = record_files(DEMAND_RECORD)
        if args.list:
            print_record_files("DEMAND", demand_record, demand_files)
        if args.download_demand_doc:
            document = next(
                (f for f in demand_files if f.get("key", "").lower() == "demand.pdf"),
                None,
            )
            if document is None:
                raise RuntimeError("DEMAND.pdf was not found in the DEMAND record")
            destination = output / "DEMAND" / "metadata" / "DEMAND.pdf"
            download_file(find_download_link(document), destination, document.get("checksum", ""))
            did_any = True
        if args.download_demand is not None:
            requested = args.download_demand or DEFAULT_DEMAND_ENVIRONMENTS
            for environment in requested:
                env = environment.upper()
                candidates = [f for f in demand_files if f.get("key", "").upper() in {
                    f"{env}_16K.ZIP", f"{env}_48K.ZIP"
                }]
                chosen = next((f for f in candidates if f["key"].lower().endswith("_16k.zip")), None)
                if chosen is None and args.allow_48k:
                    chosen = next((f for f in candidates if f["key"].lower().endswith("_48k.zip")), None)
                if chosen is None:
                    available = ", ".join(f.get("key", "") for f in candidates) or "none"
                    print(f"SKIP {env}: no permitted archive found (matching: {available})")
                    continue
                size_mb = int(chosen.get("size", 0)) / (1024 * 1024)
                key = chosen["key"]
                destination = output / "DEMAND" / "archives" / key
                print(f"\nSelected {key} ({size_mb:.1f} MiB)")
                download_file(find_download_link(chosen), destination, chosen.get("checksum", ""))
                extract_dir = output / "DEMAND" / "raw" / env
                safe_extract(destination, extract_dir)
                if args.delete_archives:
                    destination.unlink(missing_ok=True)
                did_any = True

    if args.list or args.download_sadie_d1_hrir or args.download_sadie_hrir is not None:
        sadie_record, sadie_files = record_files(SADIE_RECORD)
        if args.list:
            print_record_files("SADIE II", sadie_record, sadie_files)

        subjects: list[str] = []
        if args.download_sadie_d1_hrir:
            subjects.append("D1")
        if args.download_sadie_hrir is not None:
            subjects.extend(args.download_sadie_hrir)

        if subjects:
            # Preserve the dataset licence and release documentation with the data.
            metadata_files = {
                "LICENSE.txt": "LICENSE.txt",
                "SADIE II V2-2 README.pdf": "SADIE_II_V2-2_README.pdf",
            }
            for source_name, local_name in metadata_files.items():
                metadata_item = next(
                    (f for f in sadie_files if f.get("key", "").lower() == source_name.lower()),
                    None,
                )
                if metadata_item is None:
                    print(f"WARNING: SADIE metadata file not found: {source_name}")
                    continue
                metadata_destination = output / "SADIE_II" / "metadata" / local_name
                download_file(
                    find_download_link(metadata_item),
                    metadata_destination,
                    metadata_item.get("checksum", ""),
                )

        for subject in dict.fromkeys(s.upper() for s in subjects):
            if not (subject in {"D1", "D2"} or (subject.startswith("H") and subject[1:].isdigit())):
                raise ValueError(f"Invalid SADIE II subject ID: {subject}")
            key = f"{subject}_HRIR_SOFA.zip".lower()
            chosen = next(
                (f for f in sadie_files if f.get("key", "").lower() == key),
                None,
            )
            if chosen is None:
                raise RuntimeError(f"{subject}_HRIR_SOFA.zip was not found in the SADIE II record")
            destination = output / "SADIE_II" / "archives" / chosen["key"]
            print(f"\nSelected {chosen['key']} ({int(chosen.get('size', 0)) / (1024 * 1024):.1f} MiB)")
            download_file(find_download_link(chosen), destination, chosen.get("checksum", ""))
            safe_extract(destination, output / "SADIE_II" / "raw" / f"{subject}_HRIR_SOFA")
            if args.delete_archives:
                destination.unlink(missing_ok=True)
            did_any = True

    if args.list and not did_any:
        print("\nListing only; no data files were downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
