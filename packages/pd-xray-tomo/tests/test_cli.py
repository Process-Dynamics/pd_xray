"""S3 storage from a config entry: what is asked at the start, and how its location is reported."""

from typing import Any

import pytest

from pd_xray.tomo import cli
from pd_xray.tomo.pipeline import _location, _storage_details


class _Recorder:
    """Stands in for S3Storage: records its arguments."""

    def __init__(self, bucket: str, **kwargs: Any) -> None:
        self.bucket, self.kwargs = bucket, kwargs


def _answers(monkeypatch: pytest.MonkeyPatch, typed: list[str], hidden: list[str]) -> list[str]:
    asked: list[str] = []

    def take(answers: list[str]) -> Any:
        return lambda prompt: (asked.append(prompt), answers.pop(0))[1]

    monkeypatch.setattr("builtins.input", take(typed))
    monkeypatch.setattr(cli.getpass, "getpass", take(hidden))
    return asked


def test_s3_asks_for_location_and_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answers(monkeypatch, [" https://s3.lab ", "xray", "scans/run1"], ["AKID", "SECRET"])
    storage = cli._open_s3({"type": "s3"}, _Recorder)
    assert len(asked) == 5
    assert storage.bucket == "xray"
    assert storage.kwargs == {
        "prefix": "scans/run1",
        "endpoint_url": "https://s3.lab",
        "region": None,
        "profile": None,
        "access_key": "AKID",
        "secret_key": "SECRET",
    }


def test_s3_values_in_the_config_are_not_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answers(monkeypatch, [], [])
    spec = {"type": "s3", "endpoint_url": "https://s3.lab", "bucket": "xray", "prefix": "", "profile": "lab"}
    storage = cli._open_s3(spec, _Recorder)
    assert asked == []  # a profile: no keys asked
    assert storage.kwargs["access_key"] is None and storage.kwargs["prefix"] == ""


def test_s3_empty_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    _answers(monkeypatch, ["", "xray", ""], [""])  # AWS, bucket root, keys from ~/.aws
    storage = cli._open_s3({"type": "s3"}, _Recorder)
    assert storage.kwargs["endpoint_url"] is None and storage.kwargs["secret_key"] is None
    _answers(monkeypatch, ["", "", ""], [])
    with pytest.raises(cli.PdXrayError, match="bucket"):
        cli._open_s3({"type": "s3"}, _Recorder)


def test_s3_location_in_the_report() -> None:
    pytest.importorskip("boto3")
    from pd_xray.storage import S3Storage

    storage = S3Storage("xray", prefix="scans", endpoint_url="https://s3.lab", access_key="a", secret_key="b")
    assert _location(storage, "recon/s.zarr") == "s3://xray/scans/recon/s.zarr at https://s3.lab"
    assert _storage_details(storage) == ["  S3 endpoint https://s3.lab, bucket xray, folder scans"]
    assert _storage_details(None) == []
