"""Loading, typing, sampling and hashing of tabular batches.

The default path is CSV because it needs no extra dependencies, but the same
:class:`Table` is produced by the Parquet, PostgreSQL and S3 adapters so the
rest of the pipeline does not care where the data came from.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from drift_alert.config import SourceConfig

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "<na>"}
_INT_RE = re.compile(r"^[+-]?\d+$")


class DataError(RuntimeError):
    """Raised when a batch cannot be read or does not match the configuration."""


# ---------------------------------------------------------------------------
# Small parsers (kept explicit so failures are countable, not silent)
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in MISSING_TOKENS


def _parse_float(value: str) -> float | None:
    text = value.strip()
    if "," in text and "." in text:
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def parse_timestamp(value: str) -> float:
    """Parse a timestamp to UTC epoch seconds; NaN when unparseable."""
    text = str(value).strip()
    if not text:
        return float("nan")
    iso = text
    if iso.endswith("Z"):
        iso = iso[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        pass
    for fmt in (
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y-%m-%d %H:%M",
        "%Y%m%d",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    try:
        numeric = float(text)
    except ValueError:
        return float("nan")
    if abs(numeric) > 1e11:  # milliseconds since epoch
        numeric /= 1000.0
    return numeric


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


class Table:
    """Column-oriented batch with explicit column kinds.

    Values are stored as ``float64`` (numeric/datetime, NaN = missing) or
    object arrays of strings (categorical/text, ``None`` = missing).
    """

    def __init__(
        self,
        columns: dict[str, np.ndarray],
        kinds: dict[str, str],
        meta: dict[str, Any] | None = None,
    ) -> None:
        if not columns:
            raise DataError("cannot build an empty table")
        lengths = {len(v) for v in columns.values()}
        if len(lengths) != 1:
            raise DataError(f"columns have inconsistent lengths: {sorted(lengths)}")
        self.columns = columns
        self.kinds = kinds
        self.meta = dict(meta or {})
        self.n_rows = lengths.pop()

    # -- accessors -----------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self.columns.keys())

    def has(self, name: str) -> bool:
        return name in self.columns

    def numeric(self, name: str) -> np.ndarray:
        if name not in self.columns:
            return np.full(self.n_rows, np.nan)
        values = self.columns[name]
        if values.dtype == object:
            return np.array(
                [float("nan") if v is None else float(v) for v in values], dtype=float
            )
        return np.asarray(values, dtype=float)

    def categorical(self, name: str) -> np.ndarray:
        if name not in self.columns:
            return np.full(self.n_rows, None, dtype=object)
        return np.asarray(self.columns[name], dtype=object)

    def text(self, name: str) -> list[str]:
        values = self.categorical(name)
        return ["" if v is None else str(v) for v in values]

    def timestamps(self, name: str) -> np.ndarray:
        return self.numeric(name)

    def missing_mask(self, name: str) -> np.ndarray:
        values = self.columns.get(name)
        if values is None:
            return np.ones(self.n_rows, dtype=bool)
        if values.dtype == object:
            return np.array([v is None for v in values], dtype=bool)
        return ~np.isfinite(np.asarray(values, dtype=float))

    # -- transforms ----------------------------------------------------
    def subset(self, indices: np.ndarray) -> "Table":
        return Table(
            {name: values[indices] for name, values in self.columns.items()},
            dict(self.kinds),
            {**self.meta, "subset_of": self.meta.get("source", "unknown")},
        )

    def sample(self, n: int, seed: int = 0) -> "Table":
        if n >= self.n_rows:
            return self
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(self.n_rows, size=n, replace=False))
        return self.subset(idx)

    def with_column(self, name: str, values: np.ndarray, kind: str) -> "Table":
        columns = dict(self.columns)
        kinds = dict(self.kinds)
        columns[name] = values
        kinds[name] = kind
        return Table(columns, kinds, self.meta)

    def hash(self) -> str:
        """Stable content hash: order-independent, column-wise."""
        digest = hashlib.sha256()
        digest.update(f"rows={self.n_rows};cols={len(self.columns)}|".encode())
        for name in sorted(self.columns):
            digest.update(name.encode())
            digest.update(self.kinds.get(name, "?").encode())
            values = self.columns[name]
            if values.dtype == object:
                cleaned = sorted("" if v is None else str(v) for v in values)
                payload = "\n".join(cleaned)
            else:
                arr = np.asarray(values, dtype=float)
                arr = np.sort(arr[~np.isnan(arr)])
                payload = np.array2string(arr, precision=8, threshold=10_000_000)
            digest.update(payload.encode())
        return digest.hexdigest()

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Table(rows={self.n_rows}, columns={len(self.columns)})"


# ---------------------------------------------------------------------------
# Type inference
# ---------------------------------------------------------------------------


def infer_kind(raw_values: Sequence[str]) -> str:
    """Infer a column kind from string values.

    Rules, in order: numeric-dominant -> numeric; ISO-date-dominant ->
    datetime; long free text -> text; otherwise categorical. Integer codes with
    few distinct values are treated as categorical so a ``plan_id`` is not
    averaged.
    """
    values = [v for v in raw_values if not _is_missing(v)]
    if not values:
        return "categorical"
    step = max(1, len(values) // 5000)
    sample = values[::step][:5000]
    n = len(sample)

    parsed = [_parse_float(v) for v in sample]
    numeric_ratio = sum(p is not None for p in parsed) / n
    if numeric_ratio >= 0.98:
        all_int = all(p is not None and float(p).is_integer() for p in parsed)
        distinct = len({v.strip() for v in sample})
        if all_int and distinct <= 12 and n >= 50:
            return "categorical"
        return "numeric"

    date_ratio = sum(bool(re.match(r"^\d{4}-\d{2}-\d{2}([T ]|$)", v.strip())) for v in sample) / n
    if date_ratio >= 0.95:
        return "datetime"

    distinct_ratio = len({v.strip() for v in sample}) / n
    mean_words = sum(len(v.split()) for v in sample[:1000]) / min(1000, n)
    if mean_words >= 4 and distinct_ratio > 0.5:
        return "text"
    return "categorical"


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------


def _read_csv_rows(path: Path, delimiter: str | None = None, encoding: str = "utf-8") -> tuple[
    list[str], list[list[str]]
]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding=encoding, newline="") as fh:
        sample = fh.read(16_384)
        fh.seek(0)
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
        reader = csv.reader(fh, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DataError(f"{path} is empty") from exc
        header = [h.strip() for h in header]
        rows: list[list[str]] = []
        for lineno, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(header):
                raise DataError(
                    f"{path}:{lineno}: expected {len(header)} fields, got {len(row)}"
                )
            rows.append(row)
    return header, rows


def _build_table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    kinds: dict[str, str],
    *,
    source: str,
) -> Table:
    columns: dict[str, np.ndarray] = {}
    resolved: dict[str, str] = {}
    coerce_failures: dict[str, float] = {}
    n = len(rows)

    for j, name in enumerate(header):
        raw = [row[j] for row in rows]
        kind = kinds.get(name) or infer_kind(raw)
        resolved[name] = kind
        if kind == "numeric" or kind == "datetime":
            parser = _parse_float if kind == "numeric" else None
            out = np.full(n, np.nan)
            failures = 0
            non_null = 0
            for i, value in enumerate(raw):
                if _is_missing(value):
                    continue
                non_null += 1
                parsed = parser(value) if parser else None
                if parser is None:
                    parsed = parse_timestamp(value)
                    parsed = parsed if math.isfinite(parsed) else None
                if parsed is None:
                    failures += 1
                else:
                    out[i] = parsed
            coerce_failures[name] = failures / non_null if non_null else 0.0
            columns[name] = out
        else:
            arr = np.empty(n, dtype=object)
            for i, value in enumerate(raw):
                arr[i] = None if _is_missing(value) else str(value).strip()
            columns[name] = arr
            coerce_failures[name] = 0.0

    table = Table(columns, resolved, {"source": source, "coerce_failures": coerce_failures})
    return table


def load_csv(
    path: str | Path,
    kinds: dict[str, str] | None = None,
    delimiter: str | None = None,
    encoding: str = "utf-8",
    max_rows: int | None = None,
    seed: int = 0,
) -> Table:
    """Load a CSV/CSV.GZ batch, typing columns using declared kinds or inference."""
    file_path = Path(path)
    if not file_path.exists():
        raise DataError(f"data file not found: {file_path}")
    header, rows = _read_csv_rows(file_path, delimiter=delimiter, encoding=encoding)
    if max_rows is not None and len(rows) > max_rows:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(rows), size=max_rows, replace=False))
        rows = [rows[i] for i in keep]
    return _build_table(header, rows, kinds or {}, source=str(file_path))


# ---------------------------------------------------------------------------
# Optional adapters
# ---------------------------------------------------------------------------


def _table_from_dataframe(df: Any, kinds: dict[str, str] | None, source: str) -> Table:
    columns: dict[str, np.ndarray] = {}
    resolved: dict[str, str] = {}
    for name in df.columns:
        series = df[name]
        declared = (kinds or {}).get(name)
        if declared:
            kind = declared
        elif str(series.dtype).startswith(("int", "float", "uint")):
            kind = "numeric"
        elif str(series.dtype).startswith("datetime"):
            kind = "datetime"
        else:
            kind = infer_kind([str(v) for v in series.dropna().head(5000)])
        resolved[name] = kind
        if kind == "numeric":
            columns[name] = series.astype(float).to_numpy()
        elif kind == "datetime":
            columns[name] = series.map(
                lambda v: v.timestamp() if hasattr(v, "timestamp") else np.nan
            ).to_numpy(dtype=float)
        else:
            columns[name] = series.map(
                lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
            ).to_numpy(dtype=object)
    return Table(columns, resolved, {"source": source, "coerce_failures": {}})


def load_parquet(path: str | Path, kinds: dict[str, str] | None = None,
                 max_rows: int | None = None, seed: int = 0) -> Table:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise DataError(
            "Parquet support needs pandas + pyarrow: pip install 'drift-alert-report[parquet]'"
        ) from exc
    df = pd.read_parquet(path)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return _table_from_dataframe(df, kinds, f"parquet:{path}")


def load_postgres(dsn: str, query: str, kinds: dict[str, str] | None = None) -> Table:
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise DataError(
            "PostgreSQL support needs psycopg: pip install 'drift-alert-report[postgres]'"
        ) from exc
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(query)
        header = [d.name for d in cur.description]
        rows = cur.fetchall()
    rendered = [["" if v is None else str(v) for v in row] for row in rows]
    return _build_table(header, rendered, kinds or {}, source="postgres")


def load_s3(url: str, kinds: dict[str, str] | None = None) -> Table:
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise DataError(
            "S3 support needs boto3: pip install 'drift-alert-report[s3]'"
        ) from exc
    import io

    bucket, _, key = url.replace("s3://", "").partition("/")
    body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    if key.endswith(".parquet"):
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise DataError("Parquet from S3 needs pandas: pip install 'drift-alert-report[parquet]'") from exc
        df = pd.read_parquet(io.BytesIO(body))
        return _table_from_dataframe(df, kinds, url)
    text = body.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    rows = [row for row in reader if row]
    return _build_table(header, rows, kinds or {}, source=url)


def load_table(
    source: SourceConfig,
    kinds: dict[str, str] | None = None,
    max_rows: int | None = None,
    seed: int = 0,
) -> Table:
    """Dispatch on ``source.type`` and return a typed :class:`Table`."""
    if source.type == "csv":
        if not source.path:
            raise DataError("source.path is required for csv sources")
        return load_csv(source.path, kinds, max_rows=max_rows, seed=seed,
                        delimiter=source.options.get("delimiter"),
                        encoding=source.options.get("encoding", "utf-8"))
    if source.type == "parquet":
        if not source.path:
            raise DataError("source.path is required for parquet sources")
        return load_parquet(source.path, kinds, max_rows=max_rows, seed=seed)
    if source.type == "postgres":
        if not source.query:
            raise DataError("source.query is required for postgres sources")
        dsn = source.url or ""
        return load_postgres(dsn, source.query, kinds)
    if source.type == "s3":
        if not source.url:
            raise DataError("source.url (s3://bucket/key) is required for s3 sources")
        return load_s3(source.url, kinds)
    if source.type == "jsonl":
        return _load_jsonl(source.path or "", kinds)
    raise DataError(f"unsupported source type: {source.type}")


def _load_jsonl(path: str, kinds: dict[str, str] | None = None) -> Table:
    import json

    file_path = Path(path)
    if not file_path.exists():
        raise DataError(f"data file not found: {file_path}")
    records = [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise DataError(f"{path} contains no records")
    header = list(records[0].keys())
    rows = [["" if rec.get(h) is None else str(rec.get(h)) for h in header] for rec in records]
    return _build_table(header, rows, kinds or {}, source=str(file_path))


def duplicate_rate(table: Table, columns: Sequence[str] | None = None) -> float:
    """Share of rows that repeat an earlier row exactly (all columns by default)."""
    names = list(columns or table.names)
    if table.n_rows == 0:
        return 0.0
    arrays = [table.columns[name] for name in names]
    counter: Counter[str] = Counter()
    for i in range(table.n_rows):
        parts = []
        for arr in arrays:
            value = arr[i]
            if value is None:
                parts.append("\x00")
            elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
                parts.append("\x00")
            else:
                parts.append(str(value))
        counter["|".join(parts)] += 1
    duplicates = sum(count - 1 for count in counter.values() if count > 1)
    return duplicates / table.n_rows


def sample_table(table: Table, max_rows: int, seed: int = 0) -> Table:
    """Deterministic uniform sample; keeps all rows when the batch is small."""
    if table.n_rows <= max_rows:
        return table
    return table.sample(max_rows, seed=seed)


def format_ts(epoch_seconds: float) -> str:
    if not np.isfinite(epoch_seconds):
        return "n/a"
    return datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
