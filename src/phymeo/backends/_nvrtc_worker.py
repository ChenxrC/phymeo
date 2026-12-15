"""Single-request compiler child. Not a simulation or training entry point."""

import ctypes
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

from nvrtc_isolation import (
    canonical,
    check_identity,
    compile_program,
    digest,
    file_identity,
    publish,
    read_json,
)


def load_compiler(config):
    from ctypes import wintypes as W

    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("Windows AMD64 compiler isolation required")
    for item in config.values():
        if file_identity(item["path"]) != item:
            raise RuntimeError("Compiler DLL changed")
    # Retain handles and explicitly preload both selected DLLs for binding resolution.
    handles = [ctypes.WinDLL(config[x]["path"]) for x in ("builtins", "nvrtc")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleFileNameW.argtypes = [W.HMODULE, W.LPWSTR, W.DWORD]
    kernel.GetModuleFileNameW.restype = W.DWORD
    kernel.GetModuleHandleW.argtypes = [W.LPCWSTR]
    kernel.GetModuleHandleW.restype = W.HMODULE
    api = importlib.import_module("cuda.bindings.nvrtc")
    version = api.nvrtcVersion()
    if int(version[0]) != 0:
        raise RuntimeError("NVRTC version query failed")
    for item in config.values():
        handle = kernel.GetModuleHandleW(Path(item["path"]).name)
        buffer = ctypes.create_unicode_buffer(32768)
        if not handle or not kernel.GetModuleFileNameW(handle, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
        if file_identity(buffer.value) != item:
            raise RuntimeError("Loaded NVRTC DLL identity differs")
    binding_files = sorted(
        {
            str(Path(m.__file__).resolve())
            for name, m in sys.modules.items()
            if name.startswith("cuda.") and getattr(m, "__file__", None)
        }
    )
    files = [file_identity(p) for p in binding_files]
    files += [config["nvrtc"], config["builtins"], file_identity(sys.executable)]
    identity = dict(
        nvrtc_version=list(version[1:]),
        python=sys.version,
        files=sorted(files, key=lambda x: x["path"]),
        dll_config=config,
    )
    return api, identity, handles


def main():
    mode, folder = sys.argv[1:]
    out = Path(folder)
    if mode == "identity":
        _, identity, _handles = load_compiler(read_json(out / "identity_request.json"))
        publish(out / "identity.json", identity)
        return
    if mode != "compile":
        raise ValueError("Unsupported worker mode")
    request = read_json(out / "request.json")
    source = (out / "source.cu").read_bytes()
    if digest(source) != request["source_sha256"]:
        raise RuntimeError("Source differs from persisted request")
    check_identity(request["compiler"])
    for item in request["adapter"]:
        if file_identity(item["path"]) != item:
            raise RuntimeError("Adapter identity changed")
    api, identity, _handles = load_compiler(request["compiler"]["dll_config"])
    if identity != request["compiler"]:
        raise RuntimeError("Worker compiler identity differs")
    publish(out / "compiler_before.json", identity)
    events = []

    def event(kind, **fields):
        events.append(kind)
        with (out / "lifecycle.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, pid=os.getpid(), **fields)) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    data = compile_program(api, source, request["options"], event)
    with (out / "kernel.cubin").open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    publish(
        out / "receipt.json",
        dict(
            request_sha256=digest(canonical(request)),
            cubin_sha256=digest(data),
            compiler=identity,
            destroyed=events[-1] == "destroy_return",
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise SystemExit(1)
