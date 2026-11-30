"""Independent numerical measurements for linear-HDR denoising acceptance.

The caller supplies frozen geometric ROIs and reference provenance. No ROI is
selected from an observed denoised image. These functions never alter an image.
NumPy is optional until a measurement is requested.
"""


def _np():
    import numpy
    return numpy


def _rgb(value):
    np = _np()
    image = np.asarray(value, dtype=np.float64)
    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all():
        raise ValueError('expected a finite [height,width,3] linear RGB image')
    return image


def _mask(value, shape):
    np = _np()
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != shape or not mask.any():
        raise ValueError('ROI must be a nonempty boolean mask matching the image extent')
    return mask


def linear_luminance(rgb):
    """Scene-linear Rec.709 luminance, without exposure or display transforms."""
    return _rgb(rgb) @ _np().array((.2126,.7152,.0722))


def luminance_quality(seed_images, reference, roi):
    """Across-seed pixel noise and absolute/relative reference error in one ROI.

    The standard deviation is sqrt(mean(pixel sample variance)), ddof=1. A
    finite native reference is not treated as exact or as independent analytics.
    """
    np = _np()
    ref = _rgb(reference)
    mask = _mask(roi, ref.shape[:2])
    images = np.asarray([_rgb(image) for image in seed_images])
    if images.ndim != 4 or images.shape[0] < 2 or images.shape[1:] != ref.shape:
        raise ValueError('at least two matching independent seed images required')
    values = images @ np.array((.2126,.7152,.0722))
    target = linear_luminance(ref)
    mean = values.mean(axis=0)
    reference_mean = float(target[mask].mean())
    if abs(reference_mean) <= 1e-12:
        raise ValueError('relative brightness metric is inapplicable to a zero-luminance reference ROI')
    return dict(seed_count=len(images),roi_pixels=int(mask.sum()),
        noise_rms_standard_deviation=float(np.sqrt(np.var(values[:,mask],axis=0,ddof=1).mean())),
        mean_linear_luminance=float(mean[mask].mean()),reference_mean_linear_luminance=reference_mean,
        relative_mean_luminance_bias=float((mean[mask].mean()-reference_mean)/reference_mean),
        mean_luminance_rmse=float(np.sqrt(np.mean((mean[mask]-target[mask])**2))),
        mean_rgb_rmse=float(np.sqrt(np.mean((images.mean(axis=0)[mask]-ref[mask])**2))),
        per_seed_luminance_rmse=[float(np.sqrt(np.mean((image[mask]-target[mask])**2))) for image in values])


def detail_contrast_quality(image, reference, roi):
    """Reference-aligned modulation amplitude plus errors that expose halos.

    This least-squares contrast ratio uses every frozen ROI pixel. It does not
    pick favourable maxima/minima from either noisy or denoised output. Width
    and identity of the intended detail must be declared by the scene author.
    """
    np = _np()
    image = _rgb(image);ref = _rgb(reference)
    if image.shape != ref.shape:
        raise ValueError('detail image and reference shapes must match')
    mask = _mask(roi, ref.shape[:2])
    values = linear_luminance(image);target = linear_luminance(ref)
    centered = target[mask]-target[mask].mean()
    denominator = float(centered@centered)
    if denominator <= 1e-16:
        raise ValueError('detail contrast metric requires a nonconstant reference ROI')
    contrast = float((values[mask]-values[mask].mean())@centered/denominator)
    gradient_errors = []
    for axis in (0,1):
        a = np.diff(values,axis=axis);b = np.diff(target,axis=axis)
        left = [slice(None),slice(None)];right = list(left)
        left[axis] = slice(None,-1);right[axis] = slice(1,None)
        valid = mask[tuple(left)]&mask[tuple(right)]
        if valid.any():
            gradient_errors.extend((a[valid]-b[valid]).tolist())
    return dict(roi_pixels=int(mask.sum()),reference_aligned_contrast_ratio=contrast,
        luminance_rmse=float(np.sqrt(np.mean((values[mask]-target[mask])**2))),
        gradient_error_rms=float(np.sqrt(np.mean(np.square(gradient_errors)))) if gradient_errors else None,
        interpretation='reference-aligned local modulation; reference width/provenance declared separately; finite-reference error retained')


def edge_locations(coverage, expected_x, *, radius=8., level=.5):
    """Interpolate a unique level crossing in each frozen expected-edge window.

    Pixel coordinates denote pixel centres. Multiple crossings or no crossing
    are explicit invalid rows, never a favourable crossing selected afterwards.
    """
    np = _np()
    data = np.asarray(coverage,dtype=np.float64)
    expected = np.asarray(expected_x,dtype=np.float64)
    if data.ndim != 2 or expected.shape != (data.shape[0],) or not np.isfinite(data).all() or not np.isfinite(expected).all():
        raise ValueError('finite 2D coverage and one expected coordinate per row required')
    if not radius > 0 or not 0 < level < 1:
        raise ValueError('positive radius and level in (0,1) required')
    positions = [];invalid = []
    x = np.arange(data.shape[1],dtype=np.float64)+.5
    for row,center in enumerate(expected):
        crossings = []
        for i in range(data.shape[1]-1):
            if not center-radius <= (x[i]+x[i+1])*.5 <= center+radius:
                continue
            a,b = data[row,i]-level,data[row,i+1]-level
            # A half-open convention counts a sample exactly at the level once.
            if (a <= 0 < b) or (b <= 0 < a):
                crossings.append(float(x[i]+(-a)/(b-a)))
        if len(crossings) != 1:
            invalid.append(dict(row=row,crossings=len(crossings)))
            positions.append(None)
        else:
            positions.append(crossings[0])
    return dict(locations_px=positions,invalid_rows=invalid,level=level,window_radius_px=radius)


def edge_displacement(coverage, reference_coverage, expected_x, *, radius=8.):
    """Report maximum and mean absolute shift; invalid rows cannot pass a gate."""
    np = _np()
    if np.asarray(coverage).shape != np.asarray(reference_coverage).shape:
        raise ValueError('edge image and reference shapes must match')
    image = edge_locations(coverage,expected_x,radius=radius)
    reference = edge_locations(reference_coverage,expected_x,radius=radius)
    invalid = sorted({v['row'] for result in (image,reference) for v in result['invalid_rows']})
    if invalid:
        return dict(valid=False,invalid_rows=invalid,image=image,reference=reference)
    shifts = np.array(image['locations_px'])-np.array(reference['locations_px'])
    return dict(valid=True,row_count=len(shifts),maximum_absolute_shift_px=float(abs(shifts).max()),
        mean_absolute_shift_px=float(abs(shifts).mean()),mean_signed_shift_px=float(shifts.mean()),
        image=image,reference=reference)
