"""Small CUDA Driver-only CUBIN runner. No runtime compiler or TYX dependency."""

import ctypes as ct
import os
from contextlib import contextmanager


class Driver:
    def __init__(self, device_index, target):
        if type(device_index) is not int or device_index < 0:
            raise ValueError("AOT device_index must be a nonnegative integer")
        self.lib = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        self.context = ct.c_void_p()
        self.device = ct.c_int()
        self.modules = []
        self.buffers = {}
        self.closed = False
        self._retained = False
        self.allocated_bytes = self.freed_bytes = self.launches = 0
        self.uploaded_bytes = self.downloaded_bytes = self.syncs = 0
        self._bind("cuInit", [ct.c_uint])
        self._bind("cuDeviceGet", [ct.POINTER(ct.c_int), ct.c_int])
        self._bind("cuDeviceGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_int])
        self._bind("cuDevicePrimaryCtxRetain", [ct.POINTER(ct.c_void_p), ct.c_int])
        self._bind("cuDevicePrimaryCtxRelease_v2", [ct.c_int])
        self._bind("cuCtxPushCurrent_v2", [ct.c_void_p])
        self._bind("cuCtxPopCurrent_v2", [ct.POINTER(ct.c_void_p)])
        self._bind("cuCtxSynchronize", [])
        self._bind("cuMemAlloc_v2", [ct.POINTER(ct.c_uint64), ct.c_size_t])
        self._bind("cuMemFree_v2", [ct.c_uint64])
        self._bind("cuMemcpyHtoD_v2", [ct.c_uint64, ct.c_void_p, ct.c_size_t])
        self._bind("cuMemcpyDtoH_v2", [ct.c_void_p, ct.c_uint64, ct.c_size_t])
        self._bind("cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p])
        self._bind("cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p])
        self._bind("cuModuleUnload", [ct.c_void_p])
        self._bind(
            "cuLaunchKernel",
            [
                ct.c_void_p,
                ct.c_uint,
                ct.c_uint,
                ct.c_uint,
                ct.c_uint,
                ct.c_uint,
                ct.c_uint,
                ct.c_uint,
                ct.c_void_p,
                ct.POINTER(ct.c_void_p),
                ct.c_void_p,
            ],
        )
        self.call("cuInit", 0)
        self.call("cuDeviceGet", ct.byref(self.device), device_index)
        major, minor = ct.c_int(), ct.c_int()
        self.call("cuDeviceGetAttribute", ct.byref(major), 75, self.device)
        self.call("cuDeviceGetAttribute", ct.byref(minor), 76, self.device)
        self.target = f"sm_{major.value}{minor.value}"
        if self.target != target:
            raise ValueError(
                f"AOT target mismatch: artifact {target}, device {self.target}; no recompilation"
            )
        self.call("cuDevicePrimaryCtxRetain", ct.byref(self.context), self.device)
        self._retained = True

    def _bind(self, name, args):
        function = getattr(self.lib, name)
        function.argtypes = args
        function.restype = ct.c_int

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result != 0:
            raise RuntimeError(f"AOT CUDA Driver {name} failed with code {result}")

    @contextmanager
    def current(self):
        if self.closed:
            raise RuntimeError("AOT CUDA owner is closed")
        self.call("cuCtxPushCurrent_v2", self.context)
        try:
            yield
        finally:
            popped = ct.c_void_p()
            self.call("cuCtxPopCurrent_v2", ct.byref(popped))

    def allocate(self, name, data):
        pointer = ct.c_uint64()
        self.call("cuMemAlloc_v2", ct.byref(pointer), len(data))
        self.buffers[name] = (pointer.value, len(data))
        self.allocated_bytes += len(data)
        self.upload(name, data)

    def upload(self, name, data):
        pointer, size = self.buffers[name]
        if type(data) is not bytes or len(data) != size:
            raise ValueError("AOT buffer upload size mismatch")
        source = ct.create_string_buffer(data)
        self.call("cuMemcpyHtoD_v2", pointer, ct.cast(source, ct.c_void_p), size)
        self.uploaded_bytes += size

    def read(self, name):
        pointer, size = self.buffers[name]
        target = ct.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", ct.cast(target, ct.c_void_p), pointer, size)
        self.downloaded_bytes += size
        return target.raw

    def load(self, cubin, symbol):
        # ELF-only admission is enforced by ModelBundle; the Driver never sees PTX.
        data = ct.create_string_buffer(cubin)
        module, function = ct.c_void_p(), ct.c_void_p()
        self.call("cuModuleLoadData", ct.byref(module), ct.cast(data, ct.c_void_p))
        self.modules.append(module)
        self.call("cuModuleGetFunction", ct.byref(function), module, symbol.encode("ascii"))
        return function

    def launch(self, function, spec, dt):
        values = []
        for arg in spec["arguments"]:
            if arg["type"] == "pointer":
                value = ct.c_uint64(self.buffers[arg["buffer"]][0])
            elif arg["type"] == "i32":
                value = ct.c_int32(arg["value"])
            else:
                value = ct.c_float(dt if "dynamic" in arg else arg["value"])
            values.append(value)
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        self.call(
            "cuLaunchKernel",
            function,
            spec["grid"],
            1,
            1,
            spec["block"],
            1,
            1,
            spec["shared"],
            None,
            params,
            None,
        )
        self.launches += 1

    def sync(self):
        self.call("cuCtxSynchronize")
        self.syncs += 1

    def close(self):
        if self.closed:
            return
        errors = []
        if self._retained:
            with self.current():
                try:
                    self.sync()
                except Exception as error:
                    errors.append(error)
                for name, (pointer, size) in tuple(self.buffers.items()):
                    try:
                        self.call("cuMemFree_v2", pointer)
                        self.freed_bytes += size
                        del self.buffers[name]
                    except Exception as error:
                        errors.append(error)
                for module in tuple(self.modules):
                    try:
                        self.call("cuModuleUnload", module)
                        self.modules.remove(module)
                    except Exception as error:
                        errors.append(error)
            # A failed free/unload retains its handle and the context. Retry
            # close() on this owner; never release its last owning reference.
            if not self.buffers and not self.modules and not errors:
                try:
                    self.call("cuDevicePrimaryCtxRelease_v2", self.device)
                    self._retained = False
                except Exception as error:
                    errors.append(error)
        self.closed = not self._retained
        if errors:
            error = RuntimeError(
                "AOT resource cleanup incomplete; close() can retry: " + "; ".join(map(str, errors))
            )
            error.aot_cleanup_owner = self
            raise error
