"""`pd-xray-tomo reconstruct CONFIG.yaml [--dry-run]`: series reconstruction from a config file (extra `[pipeline]`).

The config holds `SeriesConfig` fields (grouped in sections, see `examples/pd-xray-tomo/reconstruct_series.yaml`)
plus `input.storage` and `output.storage`:

    {type: sftp, host: …, user: …, port: 22, root: /share, key_file: …, host_key: SHA256:…}
    {type: s3, endpoint_url: …, bucket: …, prefix: …, region: …, profile: …}
    {type: local, root: /data}       (or leave `storage` out: paths are local)

`output.storage: same` (the default) writes to the input storage. Passwords and S3 keys are asked for at the start,
never read from the file (S3: no keys asked with a `profile`). S3 `endpoint_url`, `bucket` and `prefix` (the folder)
left out of the file are asked for too, so `{type: s3}` keeps the whole location out of the file.
"""

import argparse
import getpass
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pd_xray.core import PdXrayError, Progress, import_optional
from pd_xray.tomo.pipeline import SeriesConfig, _location, plan_series, reconstruct_series

logger = logging.getLogger("pd_xray.tomo.cli")

_STORAGE_KEYS = {
    "local": {"type", "root"},
    "sftp": {"type", "host", "user", "port", "root", "key_file", "host_key"},
    "s3": {"type", "bucket", "prefix", "endpoint_url", "region", "profile"},
}


def _open_storage(spec: Mapping[str, Any] | None) -> Any:
    """A storage from its config entry (None: the local disk, paths as given)."""
    if spec is None:
        return None
    kind = spec.get("type")
    if kind not in _STORAGE_KEYS:
        raise PdXrayError(f"storage type must be one of {', '.join(_STORAGE_KEYS)}, got {kind!r}.")
    unknown = set(spec) - _STORAGE_KEYS[kind]
    if unknown:
        hint = (
            " Credentials are never read from the config: you are asked for the password."
            if any("pass" in k or "secret" in k or k == "key" for k in unknown)
            else ""
        )
        raise PdXrayError(f"Unknown {kind} storage keys: {', '.join(sorted(unknown))}.{hint}")
    import_optional("pd_xray.storage", "pipeline", "pd-xray-tomo")
    from pd_xray.storage import LocalStorage, S3Storage, SFTPStorage

    if kind == "local":
        return LocalStorage(spec.get("root", "/"))
    if kind == "s3":
        return _open_s3(spec, S3Storage)
    password = None
    if not spec.get("key_file"):
        password = getpass.getpass(f"Password for {spec['user']}@{spec['host']}: ")
    storage = SFTPStorage(
        spec["host"],
        spec["user"],
        port=int(spec.get("port", 22)),
        root=spec.get("root", ""),
        password=password,
        key_file=spec.get("key_file"),
        host_key=spec.get("host_key"),
    )
    del password
    storage.check()
    return storage


def _open_s3(spec: Mapping[str, Any], storage_class: Any) -> Any:
    """An S3 storage; asks for the location values missing from `spec`, and for the keys unless a profile is given."""

    def ask(key: str, prompt: str) -> str:
        return str(spec[key]) if key in spec else input(prompt).strip()

    endpoint = ask("endpoint_url", "S3 endpoint URL (empty: AWS): ")
    bucket = ask("bucket", "S3 bucket: ")
    prefix = ask("prefix", "S3 folder in the bucket (empty: the bucket root): ")
    if not bucket:
        raise PdXrayError("An S3 storage needs a bucket.")
    keys: dict[str, str | None] = {"access_key": None, "secret_key": None}
    if not spec.get("profile"):
        keys["access_key"] = getpass.getpass(f"S3 access key for {bucket} (empty: ~/.aws or the environment): ") or None
        if keys["access_key"]:
            keys["secret_key"] = getpass.getpass("S3 secret key: ")
    storage = storage_class(
        bucket,
        prefix=prefix,
        endpoint_url=endpoint or None,
        region=spec.get("region"),
        profile=spec.get("profile"),
        **keys,
    )
    del keys
    return storage


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pd-xray-tomo", description="Tomography reconstruction.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "reconstruct", help="Reconstruct a series of tomograms from a raw scan into OME-Zarr (see the config example)."
    )
    run.add_argument("config", type=Path, help="YAML config file.")
    run.add_argument("--dry-run", action="store_true", help="Check, estimate size and time; write nothing.")
    run.add_argument("--no-benchmark", action="store_true", help="Dry run without reconstructing a test slab.")
    run.add_argument("--log", type=Path, help="Also write the log to this file.")
    return parser


def _load(path: Path) -> tuple[SeriesConfig, Any, Any]:
    yaml = import_optional("yaml", "pipeline", "pd-xray-tomo")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise PdXrayError(f"{path} must hold a mapping of config sections.")
    data = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.items()}
    source_spec = data.get("input", {}).pop("storage", None)
    destination_spec = data.get("output", {}).pop("storage", "same")
    return SeriesConfig.from_dict(data), source_spec, destination_spec


class _ProgressLog:
    """Logs progress with the elapsed time and an estimate of the time left."""

    def __init__(self) -> None:
        self.started = time.perf_counter()

    def __call__(self, update: Progress) -> None:
        elapsed = time.perf_counter() - self.started
        left = ""
        if update.total and update.current:
            remaining = elapsed / update.current * (update.total - update.current)
            left = f", ~{remaining / 3600:.1f} h left"
        logger.info(
            "%s; %.0f%% of the run, %.1f h elapsed%s",
            update.message,
            100 * (update.fraction or 0),
            elapsed / 3600,
            left,
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    os.environ.setdefault("TQDM_DISABLE", "1")  # CIL's per-sinogram progress bars would flood the log
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if args.log:
        handlers.append(logging.FileHandler(args.log))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    source = destination = None
    try:
        config, source_spec, destination_spec = _load(args.config)
        source = _open_storage(source_spec)
        destination = source if destination_spec == "same" else _open_storage(destination_spec)
        if args.dry_run:
            plan = plan_series(config, source, destination, benchmark=not args.no_benchmark)
            print(plan.report())
            raise SystemExit(1 if plan.problems else 0)
        steps = reconstruct_series(config, source, destination, progress=_ProgressLog())
        logger.info(
            "Finished %d time steps: %s",
            len(steps),
            _location(destination, config.zarr_path),
        )
    except (PdXrayError, OSError) as error:  # OSError: missing folders or files, connection failures
        logger.error("%s", error)
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        logger.error("Stopped. Run the same command again to resume: finished tomograms are kept.")
        raise SystemExit(130) from None
    finally:
        for storage in {id(s): s for s in (source, destination) if s is not None}.values():
            storage.close()


if __name__ == "__main__":
    main()
