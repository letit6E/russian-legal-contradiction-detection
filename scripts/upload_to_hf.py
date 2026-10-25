"""Publish current JSONL datasets and cards with statistics computed from the rows.

Install: pip install -r requirements-hf.txt
Preview: python scripts/upload_to_hf.py --dry-run
Publish: python scripts/upload_to_hf.py
Auth: HF_TOKEN, legacy HGFACE_TOKEN, or a saved Hugging Face login.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, DatasetCardData, HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
HF_USER = "letitbE"
PARQUET_PATH = "data/train-00000-of-00001.parquet"
TRIPLET_FIELDS = ("query", "positive_id", "negative", "negative_id", "query_type")
BENCHMARK_FIELDS = (
    "file", "code", "doc_name", "block_type", "fragment", "fragment_length",
    "main_article", "main_part", "is_correct_doc", "cited_article", "cited_part",
    "corruption_type",
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def markdown_counts(counts):
    return "\n".join(f"| {key} | {count:,} |" for key, count in sorted(counts.items()))


def prepare_triplets(data_dir):
    rows = read_jsonl(data_dir / "e5_final_with_tk.jsonl")
    for i, row in enumerate(rows):
        if any(not isinstance(row.get(key), str) or not row[key] for key in TRIPLET_FIELDS):
            raise ValueError(f"Missing or invalid triplet field at row {i + 1}")
    # An explicit schema preserves metadata absent from the first row.
    schema = pa.schema([(key, pa.string()) for key in (*TRIPLET_FIELDS, "neg_type")])
    table = pa.Table.from_pylist(rows, schema=schema)
    codes = Counter(row["positive_id"].split("|", 1)[0] for row in rows)
    types = Counter(row["query_type"] for row in rows)
    body = f"""# Russian Legal Contradiction Triplets

A synthetic dataset of **{len(rows):,} triplets** for training dense retrieval
models on Russian legal text, including **{codes.get('ТК РФ', 0):,} Labour Code (ТК РФ) triplets**.

## Construction

Queries are synthetic court-ruling fragments generated with DeepSeek from legal
norms and anonymised case schemas. Positives identify the relevant article and
part. Negatives include other parts of the same article, confusable articles,
and hard negatives mined from retriever errors. Labour-dispute queries use a
dedicated worker-versus-employer prompt.

## Schema

| Column | Description |
|---|---|
| `query` | Synthetic court-ruling fragment in Russian |
| `positive_id` | Ground-truth norm: code, article and part separated by pipes |
| `negative` | Text of the negative candidate |
| `negative_id` | Identifier of the negative candidate |
| `query_type` | `entailment`, `contradiction`, or `hard_neg` |
| `neg_type` | Optional negative-construction metadata; null when absent |

## Statistics

Counts are computed from the uploaded rows.

| Code | Triplets |
|---|---|
{markdown_counts(codes)}
| **Total** | **{len(rows):,}** |

| Query type | Triplets |
|---|---|
{markdown_counts(types)}

## Related

- [Evaluation benchmark](https://huggingface.co/datasets/{HF_USER}/russian-legal-contradiction-benchmark)
- [Code](https://github.com/letit6E/russian-legal-contradiction-detection)

## License

CC BY 4.0 — synthetic queries; statutory texts are public Russian law.
"""
    return table, body


def prepare_benchmark(data_dir):
    rulings = read_jsonl(data_dir / "benchmark" / "benchmark.jsonl")
    seen = set()
    rows = []
    for ruling in rulings:
        if not isinstance(ruling.get("id"), str) or not ruling["id"] or ruling["id"] in seen:
            raise ValueError("Missing or duplicate benchmark ID")
        seen.add(ruling["id"])
        if type(ruling.get("is_correct")) is not bool:
            raise ValueError(f"Invalid correctness label: {ruling['id']}")
        for key in ("code", "doc_name", "gold_article", "gold_part", "cited_article", "cited_part"):
            if not isinstance(ruling.get(key), str):
                raise ValueError(f"Expected string {key}: {ruling['id']}")
        corruption = ruling.get("corruption_type")
        if ruling["is_correct"] and corruption is not None:
            raise ValueError(f"Correct ruling has corruption metadata: {ruling['id']}")
        if not ruling["is_correct"] and corruption not in {"swap_part", "swap_article", "nonexistent_part"}:
            raise ValueError(f"Missing or unknown corruption type: {ruling['id']}")
        for block in ("ustanovil", "postanovil"):
            fragment = ruling[block]
            if not isinstance(fragment, str) or not fragment:
                raise ValueError(f"Empty or invalid {block}: {ruling['id']}")
            rows.append({
                "file": ruling["id"], "code": ruling["code"], "doc_name": ruling["doc_name"],
                "block_type": block, "fragment": fragment, "fragment_length": len(fragment),
                "main_article": ruling["gold_article"], "main_part": ruling["gold_part"],
                "is_correct_doc": ruling["is_correct"], "cited_article": ruling["cited_article"],
                "cited_part": ruling["cited_part"], "corruption_type": corruption,
            })
    types = {"fragment_length": pa.int64(), "is_correct_doc": pa.bool_()}
    table = pa.Table.from_pylist(rows, schema=pa.schema([
        (key, types.get(key, pa.string())) for key in BENCHMARK_FIELDS
    ]))
    correct = sum(ruling["is_correct"] for ruling in rulings)
    errors = len(rulings) - correct
    codes = Counter(ruling["code"] for ruling in rulings)
    corruptions = Counter(ruling["corruption_type"] for ruling in rulings if not ruling["is_correct"])
    tk_errors = sum(ruling["code"] == "ТК" and not ruling["is_correct"] for ruling in rulings)
    body = f"""# Russian Legal Contradiction Benchmark

A synthetic benchmark of **{len(rulings):,} court rulings**
(**{len(rows):,} rows**: two text blocks per ruling) for Russian legal contradiction detection.

## Overview and construction

Each ruling contains `ustanovil` (facts) and `postanovil` (operative part), with
a label indicating whether the cited norm matches the facts. Real public rulings
from sudact.ru supplied style templates; DeepSeek generated new synthetic cases.
Labour-dispute rulings use a dedicated prompt. The corpus covers КоАП, УК and ТК.

**{errors / len(rulings):.1%} of rulings contain an injected error.** Corruptions
substitute a neighbouring part, a non-existent part, or a different article.
The release includes {tk_errors} corrupted Labour Code rulings. All counts and labels
come from the current JSONL benchmark rather than a separately exported spreadsheet.

## Schema

| Column | Description |
|---|---|
| `file` | Ruling ID; shared by its two blocks |
| `code` / `doc_name` | Legal code and source document name |
| `block_type` | `ustanovil` or `postanovil` |
| `fragment` / `fragment_length` | Block text and character count |
| `main_article` / `main_part` | Ground-truth article and part, stored as strings |
| `is_correct_doc` | True for correct qualification; false for contradiction |
| `cited_article` / `cited_part` | Article and part cited in the ruling, stored as strings |
| `corruption_type` | Error type; null for a correct ruling |

## Statistics

| Label | Rulings |
|---|---|
| Correct | {correct} |
| Contradiction | {errors} |
| **Total** | **{len(rulings)}** |

| Code | Rulings |
|---|---|
{markdown_counts(codes)}

| Corruption | Rulings |
|---|---|
{markdown_counts(corruptions)}

## Related

- [Training triplets](https://huggingface.co/datasets/{HF_USER}/russian-legal-contradiction-triplets)
- [Code](https://github.com/letit6E/russian-legal-contradiction-detection)

## License

CC BY 4.0 — synthetic texts; statutory texts are public Russian law.
"""
    return table, body


def write_artifact(name, table, body, output_dir):
    folder = output_dir / name
    parquet = folder / PARQUET_PATH
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet, compression="snappy")
    if not pq.read_table(parquet).equals(table):
        raise ValueError(f"Parquet round-trip mismatch: {name}")
    triplets = name.endswith("triplets")
    card = DatasetCardData(
        language=["ru"], license="cc-by-4.0",
        task_categories=["text-retrieval" if triplets else "text-classification"],
        tags=["legal", "russian", "synthetic", "contradiction-detection"],
        size_categories=["10K<n<100K" if triplets else "n<1K"],
        dataset_info={
            "features": [{"name": field.name, "dtype": str(field.type)} for field in table.schema],
            "splits": [{"name": "train", "num_bytes": table.nbytes, "num_examples": len(table)}],
            "download_size": parquet.stat().st_size, "dataset_size": table.nbytes,
        },
        configs=[{"config_name": "default", "data_files": [{"split": "train", "path": "data/train-*.parquet"}]}],
    )
    (folder / "README.md").write_text(f"---\n{card.to_yaml()}\n---\n\n{body}", encoding="utf-8")
    print(f"Prepared {name}: {len(table):,} rows, {parquet.stat().st_size:,} bytes", flush=True)
    return folder


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(folder, api):
    repo_id = f"{HF_USER}/{folder.name}"
    current = api.dataset_info(repo_id)
    shards = {entry.rfilename for entry in current.siblings if entry.rfilename.endswith(".parquet")}
    if shards != {PARQUET_PATH}:
        raise ValueError(f"Unexpected remote shard layout for {repo_id}: {sorted(shards)}")
    result = api.create_commit(
        repo_id=repo_id, repo_type="dataset", parent_commit=current.sha,
        operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(folder / path))
                    for path in (PARQUET_PATH, "README.md")],
        commit_message="Update Labour Code data and statistics from current local sources",
    )
    print(f"Uploaded: {result.commit_url}; verifying checksums", flush=True)
    # Check the committed revision, not the asynchronously refreshed viewer.
    # Large files are content-addressed by LFS SHA-256, so no second large
    # download is needed. Read back ordinary Git files directly.
    published = api.dataset_info(repo_id, revision=result.oid, files_metadata=True)
    remote_files = {entry.rfilename: entry for entry in published.siblings}
    for path in (PARQUET_PATH, "README.md"):
        remote = remote_files[path]
        if remote.lfs:
            checksum = remote.lfs["sha256"]
        else:
            downloaded = hf_hub_download(
                repo_id, path, repo_type="dataset", revision=result.oid,
                token=api.token, cache_dir=folder.parent / "verification-cache",
            )
            checksum = sha256(downloaded)
        if checksum != sha256(folder / path):
            raise ValueError(f"Remote checksum mismatch: {repo_id}/{path}")
    print(f"Published and verified: {result.commit_url}", flush=True)
    return {"repo_id": repo_id, "commit": result.oid, "url": result.commit_url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Prepare and validate without network access")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "backups" / "hf-publish")
    args = parser.parse_args()
    folders = []
    for suffix, prepare in (("triplets", prepare_triplets), ("benchmark", prepare_benchmark)):
        table, body = prepare(args.data_dir)
        folders.append(write_artifact(f"russian-legal-contradiction-{suffix}", table, body, args.output_dir))
    if not args.dry_run:
        api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HGFACE_TOKEN"))
        releases = [publish(folder, api) for folder in folders]
        (args.output_dir / "releases.json").write_text(json.dumps(releases, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
