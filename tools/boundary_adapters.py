"""Opt-in CPU-testable adapters for one pre-compiler CUDA boundary experiment.

No engine import, arbitrary pointer dereference, extra synchronization or retry.
"""

import ctypes
import hashlib
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path

_LOCK = threading.Lock()


@contextmanager
def atomic_hooks(specs):
    """Resolve all slots before installation; restore only our own wrappers."""
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("Diagnostic hook set already installed")
    prepared, installed = [], []
    try:
        seen = set()
        for target, name, factory in specs:
            key = (id(target), name)
            if key in seen:
                raise ValueError("Duplicate diagnostic slot")
            seen.add(key)
            original = getattr(target, name)
            if not callable(original):
                raise TypeError("Diagnostic slot is not callable")
            own = name in vars(target)
            wrapper = factory(original)
            if not callable(wrapper):
                raise TypeError("Hook factory did not return callable")
            prepared.append((target, name, original, own, wrapper))
        for item in prepared:
            target, name, _, _, wrapper = item
            setattr(target, name, wrapper)
            installed.append(item)
        yield
    finally:
        errors = []
        try:
            for target, name, original, own, wrapper in reversed(installed):
                try:
                    if getattr(target, name, None) is not wrapper:
                        raise RuntimeError("Foreign hook replacement preserved: " + name)
                    if own:
                        setattr(target, name, original)
                    else:
                        delattr(target, name)
                except BaseException as exc:
                    errors.append(type(exc).__name__ + ":" + name)
        finally:
            _LOCK.release()
        if errors:
            raise RuntimeError("Hook restoration incomplete: " + ",".join(errors))


class FileBoundaries:
    """Same resolve/read/hash semantics as pinned file_identity, separate journal."""

    def __init__(self, journal, *, cap):
        self.journal, self.cap, self.used = journal, cap, 0

    def __call__(self, path):
        if self.used >= self.cap:
            raise RuntimeError("File identity observation cap")
        index = self.used
        self.used += 1
        path = Path(path)
        self.journal.write("resolve_enter", index=index, path=str(path))
        path = path.resolve(strict=True)
        self.journal.write("resolve_return", index=index, path=str(path))
        self.journal.write("read_enter", index=index)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        self.journal.write("read_return", index=index, bytes=len(raw), content_sha256=digest)
        return dict(path=str(path), sha256=digest)


def caused_by(error, expected):
    """Match one exact registered stop instance through explicit exception causes."""
    seen = set()
    for _ in range(32):
        if error is expected:
            return True
        if error is None or id(error) in seen:
            return False
        seen.add(id(error))
        error = error.__cause__
    return False


class DriverBudget:
    # Exact APIs used by this prefix. Every other CUDA callable is refused before entry.
    ALLOWED = frozenset(
        {
            "cuInit",
            "cuDeviceGetCount",
            "cuDeviceGet",
            "cuDeviceGetAttribute",
            "cuCtxGetCurrent",
            "cuCtxSetCurrent",
            "cuDevicePrimaryCtxRetain",
            "cuMemAlloc",
            "cuMemFree",
            "cuMemcpyHtoD",
            "cuMemcpyDtoH",
            "cuCtxSynchronize",
            "cuCtxGetDevice",
            "cuDevicePrimaryCtxRelease",
        }
    )

    def __init__(self, observer, *, calls=2048, allocations=47, bytes_cap=65536):
        if min(calls, allocations, bytes_cap) <= 0:
            raise ValueError("Positive diagnostic caps required")
        self.observer = observer
        self.cap, self.alloc_cap, self.byte_cap = calls, allocations, bytes_cap
        self.charged = self.returned = self.allocations = self.allocated_bytes = 0
        self.live = {}

    def factory(self, name):
        def build(original):
            def wrapped(*args, **kwargs):
                if name not in self.ALLOWED or self.charged >= self.cap:
                    self.observer.journal.write("driver_denied", name=name, charged=self.charged)
                    raise RuntimeError("Unregistered CUDA call or exhausted budget: " + name)
                if kwargs:
                    raise ValueError("Pinned driver calls must remain positional")
                size = int(args[0]) if name == "cuMemAlloc" else 0
                if name == "cuMemAlloc" and (
                    size <= 0
                    or self.allocations >= self.alloc_cap
                    or self.allocated_bytes + size > self.byte_cap
                ):
                    raise RuntimeError("CUDA allocation cap")
                self.charged += 1
                charge = self.charged
                if name == "cuMemAlloc":
                    self.allocations += 1
                    self.allocated_bytes += size
                self.observer.journal.write(
                    "driver_charge", index=charge, name=name, allocation_bytes=size
                )
                result = self.observer.call("driver." + name, original, *args)
                status = int(result[0])
                self.returned += 1
                pointer = None
                if status == 0 and name == "cuMemAlloc":
                    pointer = int(result[1])
                    if pointer in self.live:
                        raise RuntimeError("Allocation reused while live")
                    self.live[pointer] = size
                elif status == 0 and name == "cuMemFree":
                    pointer = int(args[0])
                    if pointer not in self.live:
                        raise RuntimeError("Free without recorded allocation")
                    del self.live[pointer]
                self.observer.journal.write(
                    "driver_ack",
                    index=charge,
                    name=name,
                    status=status,
                    pointer=pointer,
                    live_allocations=len(self.live),
                )
                return result

            return wrapped

        return build


def copy_owners(observer, array, host):
    """Pinned contiguous NumPy->CudaArray copy; descriptors only, no host copy."""
    fields = vars(array)
    device = observer.owners.register(
        array,
        label="copy_device",
        domain="device",
        address=int(fields["device_ptr"]),
        nbytes=fields["nbytes"],
    )
    source = observer.owners.register(
        host,
        label="copy_host",
        domain="host",
        address=int(host.ctypes.data),
        nbytes=int(host.nbytes),
    )
    return [device, source]


def current_prepared_owners(prepared, registry, *, launch_args=None):
    """Match actual resolved replacement arguments, not stale template owners."""
    fields = vars(prepared)
    current = launch_args if launch_args is not None else fields["args"]
    if type(current) is not dict or type(fields["_weak_arguments"]) is not bool:
        raise ValueError("Unexpected prepared binding schema")
    storage, pointers = fields["_storage"], fields["_argument_pointers"]
    if (
        type(storage) is not tuple
        or len(storage) > 1024
        or not isinstance(pointers, ctypes.Array)
        or pointers._type_ is not ctypes.c_void_p
        or len(pointers) != len(storage)
    ):
        raise ValueError("Unexpected parameter storage")
    if fields["_kernel_params"] != (ctypes.addressof(pointers) if storage else 0):
        raise ValueError("Kernel parameter owner mismatch")
    tokens = [
        registry.register(prepared, label="prepared", domain="opaque"),
        registry.register(
            pointers,
            label="parameter_pointers",
            domain="parameter_storage",
            address=ctypes.addressof(pointers),
            nbytes=ctypes.sizeof(pointers),
        ),
    ]
    for index, value in enumerate(storage):
        if pointers[index] != ctypes.addressof(value):
            raise ValueError("Parameter slot owner mismatch")
        tokens.append(
            registry.register(
                value,
                label=f"slot_{index}",
                domain="parameter_storage",
                address=ctypes.addressof(value),
                nbytes=ctypes.sizeof(value),
            )
        )
    if len(fields["_arrays"]) > 1024:
        raise ValueError("Too many array bindings")
    for signature in fields["_arrays"]:
        value = current[signature.name]
        if launch_args is None and fields["_weak_arguments"]:
            if not isinstance(value, weakref.ReferenceType):
                raise ValueError("Expected weak binding")
            value = value()
        if value is None:
            raise ValueError("Current array collected")
        v = vars(value)
        if (
            v.get("_freed", True)
            or int(v["device_ptr"]) != int(signature.device_ptr)
            or v["shape"] != signature.shape
            or v["host_dtype"] != signature.dtype
        ):
            raise ValueError("Current array layout/address no longer matches")
        if launch_args is None and id(value) != signature.object_id:
            raise ValueError("Unexpected retained owner replacement")
        tokens.append(
            registry.register(
                value,
                label=signature.name,
                domain="device",
                address=int(v["device_ptr"]),
                nbytes=v["nbytes"],
            )
        )
    return tokens
