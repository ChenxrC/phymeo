"""Inspect owned Python/ctypes storage, never arbitrary host or device pointers.

Opt-in adapter for the pinned TYX PreparedCudaLaunch layout. No TYX import here.
This records declarations and Python lifetime, not validity of device allocations.
"""

import ctypes
import weakref


def prepared_owners(prepared, registry):
    fields = vars(prepared)
    storage = fields["_storage"]
    pointers = fields["_argument_pointers"]
    signatures = fields["_arrays"]
    weak = fields["_weak_arguments"]
    if type(storage) is not tuple or type(signatures) is not tuple or type(weak) is not bool:
        raise ValueError("Unexpected prepared launch schema")
    if len(storage) > 1024 or len(signatures) > 1024:
        raise ValueError("Prepared ownership descriptor cap reached")
    if (
        not isinstance(pointers, ctypes.Array)
        or pointers._type_ is not ctypes.c_void_p
        or len(pointers) != len(storage)
    ):
        raise ValueError("Invalid owned argument pointer array")
    expected = ctypes.addressof(pointers) if storage else 0
    if type(fields["_kernel_params"]) is not int or fields["_kernel_params"] != expected:
        raise ValueError("Kernel parameter pointer differs from owned storage")
    tokens = [registry.register(prepared, label="prepared", domain="opaque")]
    tokens.append(
        registry.register(
            pointers,
            label="parameter_pointers",
            domain="parameter_storage",
            address=ctypes.addressof(pointers),
            nbytes=ctypes.sizeof(pointers),
        )
    )
    for index, value in enumerate(storage):
        # addressof/sizeof accept ctypes owners; never cast an untrusted integer.
        address, size = ctypes.addressof(value), ctypes.sizeof(value)
        if pointers[index] != address:
            raise ValueError("Parameter pointer does not reference its retained owner")
        tokens.append(
            registry.register(
                value,
                label=f"parameter_{index}",
                domain="parameter_storage",
                address=address,
                nbytes=size,
            )
        )
    arrays = []
    for signature in signatures:
        if weak:
            if not isinstance(signature.value, weakref.ReferenceType):
                raise ValueError("Expected explicit weak array binding")
            value = signature.value()
        else:
            value = signature.value
        if value is None or id(value) != signature.object_id:
            raise ValueError("Array binding collected or replaced")
        shape = signature.shape
        if (
            type(shape) is not tuple
            or len(shape) > 32
            or any(type(x) is not int or x < 0 for x in shape)
        ):
            raise ValueError("Invalid declared array shape")
        token = registry.register(
            value, label=signature.name, domain="device", address=signature.device_ptr
        )
        tokens.append(token)
        arrays.append(
            dict(token=token, shape=list(shape), dtype_type=type(signature.dtype).__name__)
        )
    return dict(
        tokens=tokens,
        arrays=arrays,
        weak_arguments=weak,
        parameter_count=len(storage),
        device_pointer_validity_verified=False,
    )
