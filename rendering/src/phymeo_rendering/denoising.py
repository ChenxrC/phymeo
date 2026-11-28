"""Optional, traceable OIDN CPU filtering of scene-linear HDR images.

This is post-render spatial denoising, not a renderer or temporal accumulator.
No native-library probing occurs on import. NumPy and an explicit OIDN 2.x
library are required only when this API is used. Inputs are never overwritten.

API reference: https://www.openimagedenoise.org/documentation.html
OIDN is a separate Apache-2.0 dependency; no binary is distributed here.
"""
from dataclasses import dataclass
import ctypes as ct
import hashlib
import math
from numbers import Real
import os
from pathlib import Path
import threading
import time


class DenoisingUnavailableError(RuntimeError):
    """The explicitly requested denoiser or its dependencies are unavailable."""


class DenoisingError(RuntimeError):
    """A real OIDN operation failed; there is no substitute filtered output."""


def _numpy():
    try:
        import numpy
    except ImportError as error:
        raise DenoisingUnavailableError('OIDN image filtering requires optional NumPy') from error
    return numpy


def _image(value, name, *, signed=False, unit=False):
    np = _numpy()
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
        raise ValueError(f'{name} must have shape [height,width,3] with positive extent')
    if array.dtype.kind not in 'fiu':
        raise TypeError(f'{name} must contain real numeric values')
    # Own the storage for the full synchronous OIDN execution, including views
    # into packed AOV records. Output storage is always distinct from inputs.
    with np.errstate(over='ignore', invalid='ignore'):
        array = np.array(array, dtype='<f4', order='C', copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite representable FP32 values')
    if (array < (-1. if signed else 0.)).any() or ((unit or signed) and (array > 1.).any()):
        interval = '[-1,1]' if signed else '[0,1]' if unit else '[0,+infinity)'
        raise ValueError(f'{name} values must be in {interval}')
    return array


@dataclass(frozen=True)
class DenoisedImage:
    """Owned float32 scene-linear RGB plus the operation's actual provenance."""

    rgb: object
    metadata: dict


class OIDNDenoiser:
    """Real OIDN RT/HDR denoising on an explicitly selected CPU device.

    ``library_path`` (or PHYMEO_OIDN_LIBRARY) is mandatory;
    system PATH/default-device discovery is deliberately not used. Guides must
    share the color image's pixel reconstruction and accumulated samples.
    Signed world/view normal component averages are passed without normalizing.
    Zero no-terminal contributions remain zero, not invented surface features.
    """

    def __init__(self, library_path=None, *, num_threads=8, input_scale=1.0):
        if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not 1 <= num_threads <= 256:
            raise ValueError('num_threads must be an integer in [1,256]')
        if isinstance(input_scale, bool) or not isinstance(input_scale, Real) or not math.isfinite(input_scale) or not 0 < input_scale <= 3.4028234663852886e38:
            raise ValueError('input_scale must be positive finite FP32')
        quantized_scale = ct.c_float(input_scale).value
        if not math.isfinite(quantized_scale) or quantized_scale <= 0:
            raise ValueError('input_scale must remain positive finite after FP32 quantization')
        requested = library_path or os.environ.get('PHYMEO_OIDN_LIBRARY')
        if not requested:
            raise DenoisingUnavailableError('provide library_path or PHYMEO_OIDN_LIBRARY for an OIDN 2.x CPU library; raw HDR remains usable')
        self.path = Path(requested).expanduser().resolve()
        if not self.path.is_file():
            raise DenoisingUnavailableError(f'OIDN library does not exist: {self.path}')
        self._directory = None
        self._device = None
        self._filters = {}
        self._filter_storage = {}
        self._lock = threading.RLock()
        self._closed = False
        self.num_threads = num_threads
        self.input_scale = quantized_scale
        try:
            if os.name == 'nt':
                self._directory = os.add_dll_directory(str(self.path.parent))
            self._lib = ct.CDLL(str(self.path))
            self._bind()
            # OIDN_DEVICE_TYPE_CPU=1. Never choose DEFAULT and silently compete
            # with the renderer for its GPU device.
            self._device = self._new_device(1)
            self._check('create CPU device')
            if not self._device:
                raise DenoisingUnavailableError('OIDN did not return a CPU device')
            self._set_device_int(self._device, b'numThreads', num_threads)
            self._commit_device(self._device)
            self._check('commit CPU device')
            self.version = self._get_device_int(self._device, b'version')
            self._check('query version')
            if not 20000 <= self.version < 30000:
                raise DenoisingUnavailableError(f'OIDN 2.x required; actual runtime version={self.version}')
            self._identity = dict(library_path=str(self.path), library_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                sibling_library_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.path.parent.glob('*.dll'))
                    if p.name.startswith(('OpenImageDenoise', 'tbb'))}, runtime_version=self.version,
                device='OIDN_DEVICE_TYPE_CPU', device_type=1, num_threads=num_threads)
        except (OSError, AttributeError) as error:
            self.close()
            raise DenoisingUnavailableError(f'cannot load OIDN 2.x CPU API: {self.path}: {error}') from error
        except BaseException:
            self.close()
            raise

    def _bind(self):
        def function(name, args, result):
            value = getattr(self._lib, name)
            value.argtypes = args
            value.restype = result
            return value
        ptr = ct.c_void_p
        self._new_device = function('oidnNewDevice', [ct.c_int], ptr)
        self._set_device_int = function('oidnSetDeviceInt', [ptr,ct.c_char_p,ct.c_int], None)
        self._commit_device = function('oidnCommitDevice', [ptr], None)
        self._get_device_int = function('oidnGetDeviceInt', [ptr,ct.c_char_p], ct.c_int)
        self._get_error = function('oidnGetDeviceError', [ptr,ct.POINTER(ct.c_char_p)], ct.c_int)
        self._release_device = function('oidnReleaseDevice', [ptr], None)
        self._new_filter = function('oidnNewFilter', [ptr,ct.c_char_p], ptr)
        self._set_image = function('oidnSetSharedFilterImage', [ptr,ct.c_char_p,ptr,ct.c_int]+[ct.c_size_t]*5, None)
        self._set_bool = function('oidnSetFilterBool', [ptr,ct.c_char_p,ct.c_bool], None)
        self._set_int = function('oidnSetFilterInt', [ptr,ct.c_char_p,ct.c_int], None)
        self._set_float = function('oidnSetFilterFloat', [ptr,ct.c_char_p,ct.c_float], None)
        self._commit_filter = function('oidnCommitFilter', [ptr], None)
        self._execute_filter = function('oidnExecuteFilter', [ptr], None)
        self._release_filter = function('oidnReleaseFilter', [ptr], None)

    def _check(self, operation):
        message = ct.c_char_p()
        code = self._get_error(self._device, ct.byref(message))
        if code:
            detail = message.value.decode('utf-8', errors='replace') if message.value else 'no message'
            raise DenoisingError(f'OIDN {operation} failed ({code}): {detail}')

    def _run(self, images, *, hdr, clean_aux):
        np = _numpy()
        key = (tuple(sorted(images)), hdr, clean_aux)
        filter_handle = self._filters.get(key)
        if filter_handle is None:
            filter_handle = self._new_filter(self._device, b'RT')
            self._check('create RT filter')
            if not filter_handle:
                raise DenoisingError('OIDN returned no RT filter')
            self._filters[key] = filter_handle
        shape = next(iter(images.values())).shape
        output = np.empty(shape, dtype='<f4')
        bound_images = dict(images, output=output)
        # SharedFilterImage retains pointers rather than Python owners. Keep
        # both old and new owners through rebinding, and the new owners until
        # the next rebind or filter release, including any failed API attempt.
        self._filter_storage[key] = (self._filter_storage.get(key),bound_images)
        for name, image in bound_images.items():
            # OIDN_FORMAT_FLOAT3=3; tight three-channel CPU shared buffers.
            self._set_image(filter_handle, name.encode('ascii'), image.ctypes.data, 3,
                            shape[1], shape[0], 0, 12, shape[1]*12)
        self._set_bool(filter_handle, b'hdr', hdr)
        self._set_bool(filter_handle, b'srgb', False)
        self._set_bool(filter_handle, b'cleanAux', clean_aux)
        self._set_int(filter_handle, b'quality', 6)  # OIDN_QUALITY_HIGH
        self._set_float(filter_handle, b'inputScale', self.input_scale)
        self._commit_filter(filter_handle)
        self._check('commit RT filter')
        self._filter_storage[key] = bound_images
        self._execute_filter(filter_handle)
        self._check('execute RT filter')
        if not np.isfinite(output).all():
            raise DenoisingError('OIDN produced nonfinite HDR; output rejected')
        if hdr and (output < 0.).any():
            raise DenoisingError('OIDN produced negative HDR outside its color contract; output rejected without clamping')
        if not hdr:
            lower = -1. if 'normal' in images else 0.
            if (output < lower).any() or (output > 1.).any():
                raise DenoisingError('OIDN auxiliary prefilter output is outside its signed-normal/albedo range')
        return output

    def denoise(self, color, *, albedo=None, normal=None, prefilter_aux=False, strength=1.0):
        """Return a separate linear image; no exposure, display or time history.

        Noisy guides use cleanAux=False. The optional, explicitly labelled real
        OIDN auxiliary-prefilter route follows OIDN's final-frame example; raw
        guide arrays are retained unchanged. No rescaling by coverage occurs.
        Strength is a single global FP32 linear-HDR blend weight. The full
        filter still executes at every strength, including zero; strength1
        returns its original output and strength0 returns an input copy.
        """
        if not isinstance(prefilter_aux, bool):
            raise TypeError('prefilter_aux must be bool')
        if isinstance(strength,bool) or not isinstance(strength,Real):
            raise TypeError('strength must be a real number, not bool')
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError('strength must be finite in [0,1]')
        quantized_strength = ct.c_float(strength).value
        if strength > 0 and quantized_strength == 0:
            raise ValueError('positive strength must remain positive after FP32 quantization')
        if normal is not None and albedo is None:
            raise ValueError('normal guidance requires matching albedo guidance')
        images = {'color':_image(color, 'color')}
        for name, value in (('albedo',albedo),('normal',normal)):
            if value is not None:
                images[name] = _image(value, name, signed=name=='normal', unit=name=='albedo')
                if images[name].shape != images['color'].shape:
                    raise ValueError(f'{name} shape must match color')
        if prefilter_aux and len(images) == 1:
            raise ValueError('prefilter_aux requires auxiliary images')
        with self._lock:
            if self._closed:
                raise DenoisingError('OIDN denoiser is closed')
            begin = time.perf_counter()
            if prefilter_aux:
                for name in ('albedo','normal'):
                    if name in images:
                        images[name] = self._run({name:images[name]}, hdr=False, clean_aux=False)
            result = self._run(images, hdr=True, clean_aux=prefilter_aux)
            full_filter_sha256 = hashlib.sha256(result.tobytes()).hexdigest()
            if quantized_strength == 0:
                result = images['color'].copy()
            elif quantized_strength != 1:
                np = _numpy();weight = np.float32(quantized_strength)
                result = (images['color']*(np.float32(1)-weight)+result*weight).astype('<f4')
                if not np.isfinite(result).all() or (result < 0).any():
                    raise DenoisingError('nonfinite/negative linear-HDR strength blend; output rejected')
            return DenoisedImage(result, dict(schema='phymeo-oidn-hdr-v1', **self._identity,
                filter='RT', quality='high', hdr=True, srgb=False, input_scale=self.input_scale,
                auxiliary_features=[name for name in ('albedo','normal') if name in images],
                auxiliary_prefiltered=prefilter_aux, clean_aux=prefilter_aux,
                strength=quantized_strength,strength_requested=float(strength),
                full_filter_executed=True,full_filter_rgb_sha256=full_filter_sha256,
                strength_formula='float32((1-a)*input + a*fullOIDN), one global a for every pixel; scene-linear before exposure',
                guide_policy='same-sample terminal component averages; zero means no surface contribution; no coverage division or normal renormalization',
                source='scene-linear HDR', output='scene-linear HDR; independent optional spatially denoised output',
                temporal_history=False, exposure_applied=False, wall_seconds=time.perf_counter()-begin,
                input_image_bytes=sum(image.nbytes for image in images.values()),output_image_bytes=result.nbytes))

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for handle in self._filters.values():
                self._release_filter(handle)
            self._filters.clear()
            self._filter_storage.clear()
            if self._device:
                self._release_device(self._device)
                self._device = None
            if self._directory is not None:
                self._directory.close()
                self._directory = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()
