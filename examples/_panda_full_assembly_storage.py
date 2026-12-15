"""Bounded assembly experiment files. Hold the trainer's root writer lock while using this store."""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import warnings

import torch


DEFAULT_BUDGET = 256 << 20
HEAD = "assembly-checkpoints.json"
PENDING = ".panda-full-assembly-pending.json"
SLOTS = ("checkpoint-a.pt.gz", "checkpoint-b.pt.gz")
TMP = ".panda-full-assembly-write.tmp"
HEAD_SCHEMA = "panda-full-assembly-checkpoints-v1"
SUMMARY_SCHEMA = "panda-full-assembly-summary-v1"


def _json(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _safe_file(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"expected a regular experiment file at {path}")
    return path


def _sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _small_summary(metric):
    keys = ("worlds", "successes", "success_rate", "by_start", "ever", "active_decisions",
            "mean_return", "timeouts", "safety_failures", "transport")
    out = {k: metric[k] for k in ("mode", "update", "optimization") if k in metric}
    for section in ("training", "held_out_fork"):
        if section in metric:
            out[section] = {k: metric[section][k] for k in keys if k in metric[section]}
    return out


class AssemblyStorage:
    """One budget across all methods, including unrelated files already inside the run.

    The small manifest is the commit point. Its two entries identify exact
    checkpoint bytes. Each update replaces the inactive slot first. If that
    write or the manifest commit fails, the active checkpoint is untouched.
    gzip is lossless. Tensor and optimizer payloads are read on CPU using
    Torch's restricted weights-only loader; only a local run directory owned
    by the caller is supported.
    """

    def __init__(self, root, *, budget_bytes=DEFAULT_BUDGET, keep_full=4, legacy_sha256=None):
        if type(budget_bytes) is not int or budget_bytes <= 0 or type(keep_full) is not int or keep_full < 1:
            raise ValueError("expected positive byte budget and full metrics retention")
        self.legacy_sha256 = dict(legacy_sha256 or {})
        if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h)
               for h in self.legacy_sha256.values()):
            raise ValueError("expected lowercase trusted legacy checkpoint SHA-256")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget_bytes, self.keep_full = budget_bytes, keep_full
        self._clean_temp(self.root)
        for p in self.root.iterdir():
            if p.is_dir() and not p.is_symlink() and ((p / HEAD).is_file() or (p / PENDING).is_file()):
                self._clean_temp(p)
                self._recover(p)
        self.preflight()

    def _mode(self, mode):
        if not isinstance(mode, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", mode):
            raise ValueError("invalid training method directory")
        path = self.root / mode
        if path.is_symlink():
            raise ValueError("linked training method directories are not supported")
        path.mkdir(exist_ok=True)
        self._clean_temp(path)
        self._recover(path)
        return path

    @staticmethod
    def _clean_temp(directory):
        _safe_file(directory / TMP).unlink(missing_ok=True)

    @staticmethod
    def _recover(directory):
        """Discard only identified, uncommitted artifacts after an interrupted write."""
        path = _safe_file(directory / PENDING)
        if not path.exists():
            return
        intent = json.loads(path.read_bytes())
        current = _safe_file(directory / HEAD)
        head_bytes = current.read_bytes() if current.exists() else None
        digest = _sha(head_bytes) if head_bytes is not None else None
        if (intent.get("schema") != "panda-full-assembly-pending-v1" or intent.get("mode") != directory.name
                or type(intent.get("update")) is not int or intent["update"] < 0):
            raise ValueError("invalid assembly write journal")
        if digest == intent["before"]:
            head = json.loads(head_bytes) if head_bytes is not None else {}
            retained = {e["file"]: e["sha256"] for e in (head.get("current"), head.get("previous")) if e}
            prefix = f"update-{intent['update']:05d}"
            allowed = {*SLOTS, prefix + ".json.gz", prefix + ".summary.json"}
            for name, expected in intent["reclaim"].items():
                if name not in allowed or not re.fullmatch(r"[0-9a-f]{64}", expected):
                    raise ValueError("invalid assembly journal artifact")
                artifact = _safe_file(directory / name)
                if retained.get(name) != expected and artifact.exists() and _sha(artifact.read_bytes()) == expected:
                    artifact.unlink()
        elif digest != intent["after"]:
            raise ValueError("assembly checkpoint pointer diverged from interrupted write journal")
        _sync_dir(directory)
        path.unlink()
        _sync_dir(directory)

    def preflight(self, additional_bytes=0):
        if type(additional_bytes) is not int or additional_bytes < 0:
            raise ValueError("expected nonnegative additional bytes")
        used = 0
        for directory, _, files in os.walk(self.root, followlinks=False):
            for name in files:
                file = Path(directory) / name
                if not file.is_symlink() and file.is_file():
                    used += file.stat().st_size
        free = shutil.disk_usage(self.root).free
        if used + additional_bytes > self.budget_bytes or additional_bytes > free:
            raise OSError(f"assembly storage needs {additional_bytes} extra bytes; used={used}, "
                          f"budget={self.budget_bytes}, filesystem_free={free}")
        return dict(used_bytes=used, budget_bytes=self.budget_bytes, free_bytes=free)

    def _write(self, path, data):
        _safe_file(path)
        self.preflight(len(data))
        tmp = _safe_file(path.parent / TMP)
        try:
            with tmp.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            _sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)

    def write_json(self, name, value):
        """Write immutable root metadata under the same budget (e.g. config.json, bank.json)."""
        if name not in {"config.json", "bank.json", "null-controls.json"}:
            raise ValueError("unknown assembly root metadata file")
        p = _safe_file(self.root / name)
        encoded = _json(value)
        if p.exists():
            if _json(json.loads(p.read_bytes())) != encoded:
                raise ValueError(f"immutable assembly metadata differs at {p}")
        else:
            self._write(p, encoded)

    def _decode(self, data, compressed):
        # A compressed input limit alone cannot bound decompression. The
        # trainer's small actor, Adam and sampler fit well inside this cap.
        limit = max(self.budget_bytes, 64 << 20)
        if compressed:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as f:
                data = f.read(limit + 1)
        if len(data) > limit:
            raise ValueError("expanded checkpoint exceeds assembly storage limit")
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)

    @staticmethod
    def _check_payload(payload, mode, index=None):
        if (not isinstance(payload, dict) or payload.get("mode") != mode or type(payload.get("update")) is not int
                or payload["update"] < 0 or (index is not None and index != payload["update"])):
            raise ValueError("checkpoint update or method disagrees with its binding")
        return payload

    def _read_entry(self, directory, entry):
        name = entry["file"]
        if name not in (*SLOTS, "latest.pt"):
            raise ValueError("invalid manifest checkpoint filename")
        path = _safe_file(directory / name)
        if path.stat().st_size > self.budget_bytes:
            raise ValueError("checkpoint larger than experiment budget")
        data = path.read_bytes()
        if _sha(data) != entry["sha256"]:
            raise ValueError(f"checkpoint SHA-256 mismatch at {path}")
        return self._check_payload(self._decode(data, name in SLOTS), directory.name, entry["update"])

    def _state(self, directory):
        path = _safe_file(directory / HEAD)
        if not path.exists():
            legacy = _safe_file(directory / "latest.pt")
            if not legacy.exists():
                return None, None, None
            expected = self.legacy_sha256.get(directory.name)
            if not expected:
                raise ValueError("supply a trusted legacy_sha256 for this previous run before loading latest.pt")
            data = legacy.read_bytes()
            if _sha(data) != expected:
                raise ValueError("legacy checkpoint differs from its trusted SHA-256")
            payload = self._check_payload(self._decode(data, False), directory.name)
            entry = dict(file=legacy.name, update=payload["update"], sha256=expected)
            return None, entry, payload
        head = json.loads(path.read_bytes())
        if head.get("schema") != HEAD_SCHEMA or head.get("mode") != directory.name:
            raise ValueError("invalid assembly checkpoint manifest")
        problem = None
        for position in ("current", "previous"):
            entry = head[position]
            if entry is None:
                continue
            try:
                payload = self._read_entry(directory, entry)
            except (OSError, ValueError, EOFError) as exc:
                problem = exc
                continue
            if position == "previous":
                warnings.warn(f"recovering assembly update {entry['update']} after {problem}", RuntimeWarning)
            return head, entry, payload
        raise ValueError("no intact committed assembly checkpoint") from problem

    def load(self, mode):
        """Return the committed payload (or None for a fresh method). Legacy latest.pt is read-only here."""
        directory = self._mode(mode)
        head, entry, payload = self._state(directory)
        if head and entry == head["current"]:
            self._prune(directory, head)
        return payload

    def _prune(self, directory, head):
        current = head["current"]["update"]
        for p in directory.glob("update-*.json.gz"):
            match = re.fullmatch(r"update-(\d{5,})\.json\.gz", p.name)
            if not match or int(match[1]) > current - self.keep_full or p.is_symlink():
                continue
            summary = _safe_file(directory / (p.name[:-8] + ".summary.json"))
            if summary.is_file():
                try:
                    receipt = json.loads(summary.read_bytes())
                except (UnicodeError, ValueError):
                    continue
                if (isinstance(receipt, dict) and receipt.get("schema") == SUMMARY_SCHEMA and receipt.get("mode") == directory.name
                        and receipt.get("update") == int(match[1]) and receipt.get("metrics_sha256") == _sha(p.read_bytes())):
                    p.unlink()
        legacy = _safe_file(directory / "latest.pt")
        keep = {e["file"] for e in (head["current"], head["previous"]) if e is not None}
        if (head.get("legacy_sha256") and legacy.name not in keep and legacy.exists()
                and _sha(legacy.read_bytes()) == head["legacy_sha256"]):
            legacy.unlink()

    def commit(self, mode, payload, *, summary=None):
        """Commit the next update, its full JSON metrics and a durable small summary."""
        directory = self._mode(mode)
        head, previous, _ = self._state(directory)
        index = self._check_payload(payload, mode)["update"]
        if previous and index != previous["update"] + 1:
            raise ValueError("expected the next consecutive assembly update")
        metric = payload["metrics"]
        if metric.get("mode") != mode or metric.get("update") != index:
            raise ValueError("metric update or method differs from checkpoint")
        packed_metric = gzip.compress(_json(metric), compresslevel=1, mtime=0)
        receipt = _json(dict(schema=SUMMARY_SCHEMA, mode=mode, update=index, metrics_sha256=_sha(packed_metric),
                             summary=_small_summary(metric) if summary is None else summary))
        if len(receipt) > 64 << 10:
            raise ValueError("assembly per-update summary exceeds 64 KiB")
        stream = io.BytesIO()
        torch.save(payload, stream)
        raw = stream.getvalue()
        # Verify that all serialized state is recoverable with the restricted
        # loader before this update can supersede any previous checkpoint.
        self._check_payload(self._decode(raw, False), mode, index)
        packed_state = gzip.compress(raw, compresslevel=1, mtime=0)
        slot = SLOTS[1] if previous and previous["file"] == SLOTS[0] else SLOTS[0]
        entry = dict(file=slot, update=index, sha256=_sha(packed_state))
        legacy_sha = head.get("legacy_sha256") if head else None
        if previous and previous["file"] == "latest.pt":
            legacy_sha = previous["sha256"]
        new_head = dict(schema=HEAD_SCHEMA, mode=mode, current=entry, previous=previous, legacy_sha256=legacy_sha)
        prefix = f"update-{index:05d}"
        full, summary_path = directory / (prefix + ".json.gz"), directory / (prefix + ".summary.json")
        checkpoint = directory / slot
        bound = {e["file"] for e in (head.get("current"), head.get("previous")) if e} if head else set()
        if checkpoint.exists() and slot not in bound:
            raise FileExistsError(f"unbound assembly checkpoint destination {checkpoint}")
        if (full.exists() or summary_path.exists()) and (not head or head["current"]["update"] != index):
            raise FileExistsError(f"unbound assembly metrics at update {index}")
        head_path, head_data = directory / HEAD, _json(new_head)
        records = [(full, packed_metric), (summary_path, receipt), (checkpoint, packed_state)]
        reclaim = {path.name: _sha(data) for path, data in records if path == checkpoint or not path.exists()}
        intent = dict(schema="panda-full-assembly-pending-v1", mode=mode, update=index,
                      before=_sha(head_path.read_bytes()) if head else None, after=_sha(head_data), reclaim=reclaim)
        writes = [(directory / PENDING, _json(intent)), *records, (head_path, head_data)]
        # Include peak transient bytes, including the old destination while
        # its replacement is still temporary. Check again at each actual write.
        delta = peak = 0
        for path, data in writes:
            _safe_file(path)
            peak = max(peak, delta + len(data))
            delta += len(data) - (path.stat().st_size if path.exists() else 0)
        self.preflight(peak)
        for path, data in writes:
            self._write(path, data)
        self._recover(directory)
        self._prune(directory, new_head)
