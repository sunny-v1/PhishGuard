"""Build a labeled URL dataset from PhishTank and Tranco."""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests

from .config import (
    DEFAULT_TRAINING_SAMPLES_PER_CLASS,
    PHISHTANK_DATA_URL,
    TRANCO_DATA_URL,
    URL_DATASET_CSV,
)

RANDOM_SEED = 7
DOWNLOAD_TIMEOUT = (10, 120)
_DOMAIN_LABEL_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\Z")


def _download_file(url: str, destination: Path) -> None:
    with requests.get(
        url,
        stream=True,
        timeout=DOWNLOAD_TIMEOUT,
        headers={"User-Agent": "PhishGuard dataset preparation"},
    ) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)


def _valid_domain(value: object) -> bool:
    domain = str(value).strip().lower().rstrip(".")
    if len(domain) > 253:
        return False
    labels = domain.split(".")
    if len(labels) < 2:
        return False
    return all(
        1 <= len(label) <= 63 and _DOMAIN_LABEL_PATTERN.fullmatch(label) is not None
        for label in labels
    )


def prepare_dataset(
    phishtank_csv: Path,
    tranco_zip: Path,
    max_per_class: int = DEFAULT_TRAINING_SAMPLES_PER_CLASS,
) -> pd.DataFrame:
    """Return a balanced ``url,label`` dataset from the two local source files."""
    if max_per_class < 1:
        raise ValueError("max_per_class must be at least 1")

    phishtank = pd.read_csv(phishtank_csv, usecols=["url"], dtype={"url": "string"})
    phishing_urls = (
        phishtank["url"].dropna().str.strip().str.lower()
        .loc[lambda values: values.str.startswith(("http://", "https://"))]
        .drop_duplicates()
    )

    with zipfile.ZipFile(tranco_zip) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("The Tranco archive does not contain a CSV file.")
        with archive.open(csv_names[0]) as source:
            tranco = pd.read_csv(
                source,
                header=None,
                names=["rank", "domain"],
                usecols=[1],
                dtype={1: "string"},
            )

    domains = tranco["domain"].dropna().str.strip().str.lower().drop_duplicates()
    domains = domains.loc[domains.map(_valid_domain)]
    benign_urls = ("https://" + domains).drop_duplicates()

    phishing = pd.DataFrame({"url": phishing_urls, "label": 1})
    benign = pd.DataFrame({"url": benign_urls, "label": 0})

    benign = benign.loc[~benign["url"].isin(set(phishing["url"]))]
    sample_count = min(max_per_class, len(phishing), len(benign))
    if sample_count == 0:
        raise ValueError("Both source files must provide at least one usable URL.")
    phishing = phishing.sample(n=sample_count, random_state=RANDOM_SEED)
    benign = benign.sample(n=sample_count, random_state=RANDOM_SEED)
    dataset = pd.concat([phishing, benign], ignore_index=True)
    dataset = dataset.drop_duplicates(subset="url", keep="first")
    return dataset.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def write_dataset(dataset: pd.DataFrame, destination: Path) -> None:
    """Write a dataset atomically so an interrupted run preserves the old file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            dataset.to_csv(temporary, index=False, columns=["url", "label"])
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build data/urls.csv from the PhishTank and Tranco public lists."
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_TRAINING_SAMPLES_PER_CLASS,
        help="Maximum number of phishing and benign examples to include (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=URL_DATASET_CSV,
        help="Output CSV path (default: data/urls.csv).",
    )
    args = parser.parse_args()
    if args.max_per_class < 1:
        parser.error("--max-per-class must be at least 1")

    with tempfile.TemporaryDirectory(prefix="phishguard-data-") as temp_dir:
        temp_path = Path(temp_dir)
        phishtank_path = temp_path / "phishtank.csv"
        tranco_path = temp_path / "tranco.zip"
        print("Downloading PhishTank online-valid URLs...")
        _download_file(PHISHTANK_DATA_URL, phishtank_path)
        print("Downloading the Tranco top-1m list...")
        _download_file(TRANCO_DATA_URL, tranco_path)
        dataset = prepare_dataset(phishtank_path, tranco_path, args.max_per_class)

    write_dataset(dataset, args.output)
    counts = dataset["label"].value_counts().sort_index()
    print(
        f"Wrote {len(dataset):,} rows to {args.output} "
        f"({counts.get(0, 0):,} benign, {counts.get(1, 0):,} phishing)."
    )


if __name__ == "__main__":
    main()
