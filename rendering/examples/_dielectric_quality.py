"""Independent image-quality measurements, never a display-space renderer.

The polygon area is an exact geometric coverage reference up to FP64 arithmetic.
The matched-IOR volume reference intersects analytic halfspaces and integrates
Beer transmittance with stated pixel quadrature. Neither calls native shaders,
triangle intersection code or a complete third-party renderer.
"""
import math


def polygon_area(points):
    if len(points)<3:return 0.
    return abs(math.fsum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,points[1:]+points[:1])))/2


def clip_polygon(points,axis,bound,keep_above):
    result=[]
    if not points:return result
    previous=points[-1]
    previous_inside=previous[axis]>=bound if keep_above else previous[axis]<=bound
    for current in points:
        inside=current[axis]>=bound if keep_above else current[axis]<=bound
        if inside!=previous_inside:
            t=(bound-previous[axis])/(current[axis]-previous[axis])
            result.append(tuple(a+t*(b-a) for a,b in zip(previous,current)))
        if inside:result.append(current)
        previous,previous_inside=current,inside
    return result


def exact_pixel_coverage(points,width,height):
    """Area of a projected polygon in each unit-square pixel; no GPU input."""
    import numpy as np
    result=np.zeros((height,width),dtype=np.float64)
    for y in range(height):
        for x in range(width):
            clipped=list(points)
            for axis,bound,above in ((0,x,True),(0,x+1,False),(1,y,True),(1,y+1,False)):
                clipped=clip_polygon(clipped,axis,bound,above)
            result[y,x]=min(1.,max(0.,polygon_area(clipped)))
    return result


def slanted_edge_coverage(width,height,*,slope=.375,intercept=32.125):
    polygon=[(-width,-height),(intercept-slope*height,-height),
             (intercept+2*slope*height,2*height),(-width,2*height)]
    return exact_pixel_coverage(polygon,width,height)


def halfspace_path_length(directions,planes,origin=(0.,0.,0.)):
    """Distance inside a convex solid n.P<=h along normalized positive rays."""
    import numpy as np
    directions=np.asarray(directions,dtype=np.float64)
    entry=np.zeros(directions.shape[:-1]);exit=np.full(entry.shape,np.inf)
    valid=np.ones(entry.shape,dtype=bool)
    for normal,bound in planes:
        denominator=sum(directions[...,i]*normal[i] for i in range(3))
        numerator=bound-sum(a*b for a,b in zip(normal,origin))
        valid &= ~((denominator==0)&(numerator<0))
        ratio=np.divide(numerator,denominator,out=np.zeros_like(denominator),where=denominator!=0)
        entry=np.where(denominator<0,np.maximum(entry,ratio),entry)
        exit=np.where(denominator>0,np.minimum(exit,ratio),exit)
    valid &= (exit>=entry)&np.isfinite(exit)
    return np.where(valid,np.maximum(exit-entry,0.),0.)


def prism_transmittance_reference(width,height,*,fx,fy,cx,cy,side_slope,side_intercept,
                                   xmin=-4.,ymin=-2.,ymax=2.,back=-2.4,front=-2.,
                                   attenuation=.0625,distance=1.,samples_per_axis=32):
    """Independent analytic-volume, matched-IOR, uniform-env pixel quadrature.

    The volume is x>=xmin, ymin<=y<=ymax, back<=z<=front,
    x-side_slope*y<=side_intercept. The result is transmittance, not RGB.
    Run a second finer quadrature to measure numerical reference convergence.
    """
    import numpy as np
    if type(samples_per_axis) is not int or samples_per_axis<1:
        raise ValueError('positive integer samples_per_axis required')
    if not 0<attenuation<=1 or not distance>0:
        raise ValueError('attenuation in (0,1] and positive metre distance required')
    planes=[((-1.,0.,0.),-xmin),((0.,-1.,0.),-ymin),((0.,1.,0.),ymax),
            ((0.,0.,-1.),-back),((0.,0.,1.),front),((1.,-side_slope,0.),side_intercept)]
    offset=(np.arange(samples_per_axis,dtype=float)+.5)/samples_per_axis
    sy,sx=np.meshgrid(offset,offset,indexing='ij')
    x=(np.arange(width)[:,None,None]+sx-cx)/fx
    result=np.empty((height,width),dtype=np.float64)
    for row in range(height):
        y=np.broadcast_to((cy-row-sy)/fy,x.shape)
        d=np.stack((np.broadcast_to(x,y.shape),y,-np.ones_like(y)),axis=-1)
        d/=np.linalg.norm(d,axis=-1,keepdims=True)
        lengths=halfspace_path_length(d,planes)
        result[row]=np.exp(math.log(attenuation)*lengths/distance).mean(axis=(1,2))
    return result


def image_error(image,reference,mask=None):
    import numpy as np
    image=np.asarray(image,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
    if image.shape!=reference.shape:raise ValueError('image/reference shape mismatch')
    difference=image-reference
    if mask is not None:difference=difference[mask];reference=reference[mask]
    if not difference.size or not np.isfinite(difference).all():raise ValueError('empty or nonfinite comparison')
    rmse=float(np.sqrt(np.mean(difference*difference)))
    return dict(samples=int(difference.size),mae=float(np.abs(difference).mean()),rmse=rmse,
                normalized_rmse=rmse/max(float(np.sqrt(np.mean(reference*reference))),1e-12),
                maximum_absolute_error=float(np.abs(difference).max()))


def seed_noise(images,mask=None):
    """Across-seed population standard deviation; no IID/CI assertion."""
    import numpy as np
    values=np.asarray(images,dtype=np.float64)
    if len(values)<2:raise ValueError('at least two seed images required')
    variance=values.var(axis=0)
    if mask is not None:variance=variance[mask]
    return dict(seed_count=len(values),rms_standard_deviation=float(np.sqrt(variance.mean())))


def temporal_residual(frames,reference_frames):
    """Flicker of matched-view residuals; physical camera motion is removed."""
    import numpy as np
    frames=np.asarray(frames,dtype=np.float64);reference_frames=np.asarray(reference_frames,dtype=np.float64)
    if frames.shape!=reference_frames.shape or len(frames)<2:raise ValueError('matched sequence with at least two frames required')
    residual=frames-reference_frames
    changes=np.diff(residual,axis=0)
    return dict(frame_count=len(frames),residual_rms=float(np.sqrt(np.mean(residual*residual))),
                residual_change_rms=float(np.sqrt(np.mean(changes*changes))),
                reference='matched-camera reference frames; includes their finite sampling error')


def interior_gradient_error(image,reference,mask):
    """Interior finite-difference error; MC noise is not separated automatically."""
    import numpy as np
    image=np.asarray(image,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
    residual=image-reference
    gx=residual[:,1:]-residual[:,:-1];gy=residual[1:]-residual[:-1]
    mx=mask[:,1:]&mask[:,:-1];my=mask[1:]&mask[:-1]
    squared=np.concatenate((gx[mx].ravel()**2,gy[my].ravel()**2))
    if not squared.size:raise ValueError('interior mask has no adjacent samples')
    return dict(gradient_error_rms=float(np.sqrt(squared.mean())),
                interpretation='joint faceting/aliasing/MC error against stated reference, not a pure facet detector')
