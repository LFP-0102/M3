import json

import pytest
from pydantic import ValidationError

from m3_platform.data_pipeline.contract import DatasetManifest


def _payload():
    return {
        "schema_version": "m3.parquet.v1",
        "event_mode": "proxy_events",
        "paper_encoding": {"format": "paper_m3_v1"},
        "partitions": [{"path": "20240101/000001/events.parquet", "size": 3, "sha256": "abc"}],
        "source": {"format": "parquet", "root": "/data"},
    }


def test_event_mode_is_required_and_enum():
    payload = _payload(); payload.pop("event_mode")
    with pytest.raises(ValidationError):
        DatasetManifest.from_dict(payload)
    payload["event_mode"] = "guess"
    with pytest.raises(ValidationError):
        DatasetManifest.from_dict(payload)


def test_canonical_manifest_hash_is_order_independent():
    first = _payload()
    second = json.loads(json.dumps(first))
    second = {k: second[k] for k in reversed(list(second))}
    assert DatasetManifest.from_dict(first).manifest_hash() == DatasetManifest.from_dict(second).manifest_hash()

def test_hash_fields_do_not_make_manifest_hash_self_referential():
    first = _payload(); first["manifest_hash"] = "old"
    second = dict(first); second["manifest_hash"] = "new"
    assert DatasetManifest.from_dict(first).manifest_hash() == DatasetManifest.from_dict(second).manifest_hash()
