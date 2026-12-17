"""Bridge the two public TYX conditional-loop APIs used by the constraint solver."""

import ctypes
import inspect
from functools import lru_cache
from weakref import finalize


def conditional_api(wp):
  capture = getattr(wp, "capture_while", None)
  if capture is None or not wp.is_conditional_graph_supported():
    return None
  params = inspect.signature(capture).parameters
  if "while_body" in params:
    return "warp"
  if {"body", "set_condition", "owners", "stream"} <= params.keys():
    return "device_predicate"
  return None


def _result(operation, response):
  status, *values = response
  if int(status):
    raise RuntimeError(f"{operation}: {status}")
  return values[0] if values else None


@lru_cache(maxsize=8)
def _compile_predicate(sm):
  from cuda.bindings import nvrtc

  source = b"""
extern "C" __device__ __cudart_builtin__
void cudaGraphSetConditional(unsigned long long, unsigned int);
extern "C" __global__ void mujoco_tyx_set_solving(unsigned long long handle, const int* nsolving) {
    cudaGraphSetConditional(handle, *nsolving > 0);
}
"""
  program = _result("nvrtcCreateProgram", nvrtc.nvrtcCreateProgram(source, b"solver_condition.cu", 0, [], []))
  try:
    options = [f"--gpu-architecture=sm_{sm}".encode()]
    status, = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if int(status):
      log = bytearray(_result("nvrtcGetProgramLogSize", nvrtc.nvrtcGetProgramLogSize(program)))
      _result("nvrtcGetProgramLog", nvrtc.nvrtcGetProgramLog(program, log))
      message = log.rstrip(b"\0").decode(errors="replace")
      raise RuntimeError(f"nvrtcCompileProgram: {status}, {message}")
    cubin = bytearray(_result("nvrtcGetCUBINSize", nvrtc.nvrtcGetCUBINSize(program)))
    _result("nvrtcGetCUBIN", nvrtc.nvrtcGetCUBIN(program, cubin))
    return bytes(cubin)
  finally:
    _result("nvrtcDestroyProgram", nvrtc.nvrtcDestroyProgram(program))


class SolverCondition:
  """A CUDA library retained by the model and by every graph which uses it."""

  def __init__(self, ordinal):
    from cuda.bindings import driver

    device = _result("cuDeviceGet", driver.cuDeviceGet(ordinal))
    attrs = driver.CUdevice_attribute
    major = _result("compute capability major", driver.cuDeviceGetAttribute(
      attrs.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device))
    minor = _result("compute capability minor", driver.cuDeviceGetAttribute(
      attrs.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device))
    code = bytearray(_compile_predicate(f"{major}{minor}"))
    library = _result("cuLibraryLoadData", driver.cuLibraryLoadData(code, [], [], 0, [], [], 0))
    # cuLibraryUnload is context-independent. Graph.destroy releases its owners
    # only after the graph has finished using the function.
    release = finalize(self, driver.cuLibraryUnload, library)
    try:
      kernel = _result("cuLibraryGetKernel", driver.cuLibraryGetKernel(library, b"mujoco_tyx_set_solving"))
      # Force lazy module/function loading before the first captured launch.
      # TYX hardware arrays and streams on this backend use the primary context.
      primary = _result("cuDevicePrimaryCtxRetain", driver.cuDevicePrimaryCtxRetain(device))
      try:
        _result("cuCtxPushCurrent", driver.cuCtxPushCurrent(primary))
        try:
          context_function = _result("cuKernelGetFunction", driver.cuKernelGetFunction(kernel))
          _result("cuFuncLoad", driver.cuFuncLoad(context_function))
        finally:
          _result("cuCtxPopCurrent", driver.cuCtxPopCurrent())
      finally:
        _result("cuDevicePrimaryCtxRelease", driver.cuDevicePrimaryCtxRelease(device))
      # cuLaunchKernel accepts a context-less CUkernel cast to CUfunction.
      self.function = driver.CUfunction(int(kernel))
    except BaseException:
      release()
      raise
    self.driver = driver
    self.ordinal = ordinal

  def enqueue(self, handle, counter, stream):
    if stream.device_ordinal != self.ordinal:
      raise ValueError("constraint condition must use the model's CUDA device")
    handle_arg = ctypes.c_uint64(handle)
    pointer_arg = ctypes.c_void_p(counter.__cuda_array_interface__["data"][0])
    params = (ctypes.c_void_p * 2)(ctypes.addressof(handle_arg), ctypes.addressof(pointer_arg))
    _result("cuLaunchKernel solver condition", self.driver.cuLaunchKernel(
      self.function, 1, 1, 1, 1, 1, 1, 0, self.driver.CUstream(int(stream.handle)), ctypes.addressof(params), 0
    ))


def run_cpu_iterations(counter, iterations, body):
  """CPU launches are synchronous, so one borrowed view tracks all remaining worlds."""
  from tyx import CpuLaunchBatchError

  try:
    remaining = counter.host_view()
  except CpuLaunchBatchError:
    # A captured batch must also work for later inputs with different convergence.
    for _ in range(iterations):
      body()
    return
  for _ in range(iterations):
    if remaining[0] == 0:
      break
    body()


def run_device_while(wp, condition, counter, iterations, body, owners):
  """Run one device-conditioned body in a CUDA graph or check one int32 between eager iterations."""
  if iterations == 0:
    return
  stream = wp.get_stream()
  if stream.is_capturing:
    # TYX also exposes trace/list graphs on this stream. They cannot represent
    # CUDA condition nodes. An external capture has no TYX graph owner either.
    from tyx.graph import active_graph
    graph = active_graph()
    if graph is None or graph.mode != "cuda_stream" or int(graph.stream.handle) != int(stream.handle):
      for _ in range(iterations):
        body()
      return
    wp.capture_while(body, lambda handle: condition.enqueue(handle, counter, stream),
                     stream=stream, owners=(condition, counter, *owners))
    return
  # nsolving starts at nworld > 0. solve_done decrements once per world,
  # including any world reaching its configured final iteration.
  for index in range(iterations):
    body()
    if index + 1 < iterations and int(counter.numpy(stream=stream)[0]) == 0:
      break
