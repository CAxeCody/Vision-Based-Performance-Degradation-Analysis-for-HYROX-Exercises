"""UTF-8 exports: validate first, exclusively create files, never overwrite."""
import csv
import json
import math
from pathlib import Path
from .schemas import FRAME_FIELDS, REP_FIELDS, validate_rows


def clean(value):
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def write_csv(path, rows, kind):
    rows = [{k: clean(v) for k, v in row.items()} for row in rows]
    validate_rows(rows, kind)
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FRAME_FIELDS if kind == "frames" else REP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_table(path, rows, fields, validator=None):
    """Keyed exercise/diagnostic supplements; caller supplies an explicit contract."""
    rows = [{k: clean(v) for k, v in row.items()} for row in rows]
    if any(set(row) != set(fields) for row in rows):
        raise ValueError("Supplement columns do not match declared fields")
    if validator:
        validator(rows)
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
