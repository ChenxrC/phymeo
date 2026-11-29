"""CPU-authored, continuous falling-water geometry for Phymeo rendering.

Metres, right handed, Y up. The pool mean level is y=0 and the impact is at
(0, 0, 0). One welded, outward-wound boundary joins pool, impact skirt and jet;
there are no overlapping transparent droplets or independent splash shells.

This is an analytic demonstration of established inflow, not a fluid solver.
Gravity narrows the jet, disturbances advect down it, and gravity-capillary
waves spread out from the impact. The animation is deterministic in absolute
time and has fixed topology. Pool level is imposed, not a volume-conserving
simulation. Topology validation does not prove arbitrary self-intersections.

Native scenes currently upload meshes once. Consumers must upload each sampled
geometry as a new static asset, either in separate owners or in finite banks of
consecutive absolute-time frames. This module never creates a renderer/device.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

from phymeo_rendering.assets import Mesh
from phymeo_rendering.mesh_data import TriangleMesh, load_mesh
from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary

from _dielectric_scene import box, write_mesh


Vec3 = tuple[float, float, float]


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite positive number')
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number')


def _f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


@dataclass(frozen=True, slots=True)
class FallingWaterConfig:
    """Geometry quality and dimensions; the defaults make 8,960 triangles."""

    pool_width: float = 3.6
    pool_length: float = 2.6
    pool_depth: float = .45
    fall_height: float = 2.0
    nozzle_radius: float = .065
    inlet_speed: float = 1.1
    impact_radius: float = .135
    wall_thickness: float = .12
    wall_lip: float = .10
    angular_segments: int = 64
    pool_rings: int = 32
    jet_rings: int = 36
    # Nominal forcing period, not a loop length: a second incommensurate
    # sqrt(2)-frequency driver models a weak pump/impact modulation.
    period_s: float = 2.0

    def __post_init__(self):
        for name in ('pool_width', 'pool_length', 'pool_depth', 'fall_height',
                     'nozzle_radius', 'inlet_speed', 'impact_radius',
                     'wall_thickness', 'wall_lip', 'period_s'):
            _positive(getattr(self, name), name)
        if self.pool_width < 1.2 or self.pool_length < 1.2:
            raise ValueError('pool dimensions must be at least 1.2 m')
        if not .15 <= self.pool_depth <= 2.0 or not .5 <= self.fall_height <= 5.0:
            raise ValueError('supported pool depth .15..2 m; fall height .5..5 m')
        if not .025 <= self.nozzle_radius <= .10:
            raise ValueError('nozzle_radius must be .025.. .10 m')
        if not max(.11, 1.6*self.nozzle_radius) <= self.impact_radius <= .22:
            raise ValueError('impact_radius must contain the jet and be .11.. .22 m')
        for name, minimum, maximum in (('angular_segments', 24, 128),
                                        ('pool_rings', 12, 96),
                                        ('jet_rings', 16, 96)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f'{name} must be an integer in {minimum}..{maximum}')
        if self.angular_segments % 8:
            raise ValueError('angular_segments must be divisible by eight')
        triangles = 2*self.angular_segments*(self.pool_rings+self.jet_rings+2)
        if triangles > 65536:
            raise ValueError('configured geometry exceeds the public mesh face limit')


@dataclass(frozen=True, slots=True)
class WaterMeshData:
    positions: tuple[Vec3, ...]
    normals: tuple[Vec3, ...]
    triangles: tuple[tuple[int, int, int], ...]
    bounds_low: Vec3
    bounds_high: Vec3
    time_s: float

    def as_triangle_mesh(self):
        """CPU validator input; the digest describes these decoded arrays."""
        digest = hashlib.sha256()
        for p in self.positions:
            digest.update(struct.pack('<3f', *p))
        for n in self.normals:
            digest.update(struct.pack('<3f', *n))
        for f in self.triangles:
            digest.update(struct.pack('<3I', *f))
        return TriangleMesh(self.positions, self.normals, self.triangles,
                            digest.hexdigest())


@dataclass(frozen=True, slots=True)
class FallingWaterFrameAssets:
    water: Mesh
    geometry: WaterMeshData
    static_meshes: tuple[Mesh, ...]


def _normals(positions, triangles):
    totals = [[0., 0., 0.] for _ in positions]
    for a, b, c in triangles:
        p, q, r = positions[a], positions[b], positions[c]
        u = tuple(q[i]-p[i] for i in range(3))
        v = tuple(r[i]-p[i] for i in range(3))
        n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        if math.hypot(*n) == 0:
            raise ValueError('authored water contains a degenerate triangle')
        for index in (a, b, c):
            for axis in range(3):
                totals[index][axis] += n[axis]
    result = []
    for total in totals:
        length = math.hypot(*total)
        if length == 0 or not math.isfinite(length):
            raise ValueError('authored water normal is invalid')
        result.append(tuple(_f32(x/length) for x in total))
    return tuple(result)


class FallingWaterGeometry:
    """A pure time-to-mesh provider plus the existing Phymeo glTF writer.

    ``geometry_at(t)`` does not write files. ``write_frame_assets(t, i)`` emits a
    distinct water asset; all meshes already use world coordinates, so use
    identity poses when active. Materials, nodes, camera and scene keys are the
    consumer's responsibility. ``static_meshes`` contains only opaque pool
    substrate/walls. Their top/boundary surfaces intrude 2 mm into the water to
    avoid coincident transparent and opaque triangles; opaque hits terminate
    transport normally. Do not assign a dielectric material to these boxes.
    """

    def __init__(self, root, config=FallingWaterConfig()):
        if not isinstance(config, FallingWaterConfig):
            raise TypeError('config must be FallingWaterConfig')
        self.root = Path(root)
        self.config = config
        self._static_meshes = None
        self._omega0 = 2*math.pi/config.period_s
        self._secondary_omega = math.sqrt(2)*self._omega0
        modes = []
        # These roots depend only on configuration, never on vertex/time.
        for omega, amplitude in ((4*self._omega0, .012), (self._secondary_omega, .005)):
            lo, hi = 0., 200.
            for _ in range(45):
                k = (lo+hi)/2
                rhs = (9.81*k+.000072*k**3)*math.tanh(k*config.pool_depth)
                if rhs < omega*omega:
                    lo = k
                else:
                    hi = k
            modes.append(((lo+hi)/2, omega, amplitude))
        self._wave_modes = tuple(modes)
        # The breakpoints include the exact rectangle corner directions. No
        # diagonal chord clips a corner of the water or tank footprint.
        corner = math.atan2(config.pool_length, config.pool_width)
        breaks = (0., corner, math.pi/2, math.pi-corner, math.pi,
                  math.pi+corner, 3*math.pi/2, 2*math.pi-corner, 2*math.pi)
        per_octant = config.angular_segments//8
        self._angles = tuple(breaks[k]+(breaks[k+1]-breaks[k])*j/per_octant
                             for k in range(8) for j in range(per_octant))
        self._triangles = self._topology()

    @property
    def nozzle_position(self):
        return (0., self.config.fall_height, 0.)

    @property
    def pool_bounds(self):
        c = self.config
        return ((-c.pool_width/2, -c.pool_depth, -c.pool_length/2),
                (c.pool_width/2, 0., c.pool_length/2))

    @property
    def static_meshes(self):
        if self._static_meshes is None:
            c = self.config
            x, z, w = c.pool_width/2, c.pool_length/2, c.wall_thickness
            floor = box(self.root/'static', 'pool_floor',
                        (-x-w, -c.pool_depth-w, -z-w), (x+w, -c.pool_depth+.002, z+w))
            walls = (
                box(self.root/'static', 'pool_west', (-x-w, -c.pool_depth, -z-w), (-x+.002, c.wall_lip, z+w)),
                box(self.root/'static', 'pool_east', (x-.002, -c.pool_depth, -z-w), (x+w, c.wall_lip, z+w)),
                box(self.root/'static', 'pool_north', (-x, -c.pool_depth, -z-w), (x, c.wall_lip, -z+.002)),
                box(self.root/'static', 'pool_south', (-x, -c.pool_depth, z-.002), (x, c.wall_lip, z+w)),
            )
            self._static_meshes = (floor,)+walls
        return self._static_meshes

    def _topology(self):
        c, faces = self.config, []
        n = c.angular_segments
        for i in range(c.pool_rings):
            for j in range(n):
                k = (j+1) % n
                a, b, d, e = i*n+j, i*n+k, (i+1)*n+j, (i+1)*n+k
                faces.extend(((a, b, d), (b, e, d)))
        # The first jet row IS the pool's inner ring, with identical indices.
        lower = 0
        first_jet = (c.pool_rings+1)*n
        for i in range(c.jet_rings):
            upper = first_jet+i*n
            for j in range(n):
                k = (j+1) % n
                faces.extend(((lower+j, upper+j, lower+k),
                              (lower+k, upper+j, upper+k)))
            lower = upper
        bottom = first_jet+c.jet_rings*n
        top_center, bottom_center = bottom+n, bottom+n+1
        outer = c.pool_rings*n
        for j in range(n):
            k = (j+1) % n
            faces.extend(((outer+j, outer+k, bottom+j),
                          (outer+k, bottom+k, bottom+j),
                          (top_center, lower+k, lower+j),
                          (bottom_center, bottom+j, bottom+k)))
        return tuple(faces)

    def _impact_radius(self, theta, t):
        return self.config.impact_radius*(1+.018*math.sin(3*theta-3*self._omega0*t)
                                         +.004*math.sin(theta-self._secondary_omega*t))

    def _surface_height(self, r, theta, t, radial_fraction):
        # Precomputed gravity-capillary modes include finite-depth dispersion.
        # The lower-frequency incommensurate wave reflects weak inflow beating;
        # it prevents a short repeated geometric clip over the 10 s inspection.
        height = 0.
        for k, omega, amplitude in self._wave_modes:
            height += amplitude*math.exp(-r/1.15)/math.sqrt(1+r/.16)*math.sin(k*r-omega*t)
        crown = .055*math.exp(-((r-.205)/.080)**2)
        crown *= (1+.24*math.sin(5*theta-3*self._omega0*t)
                  +.08*math.sin(2*theta-self._secondary_omega*t))
        # A smooth boundary envelope makes the pool edge exactly stationary.
        return (height+crown)*(1-radial_fraction*radial_fraction)**2

    def geometry_at(self, time_s):
        if isinstance(time_s, bool) or not isinstance(time_s, (int, float)):
            raise ValueError('time_s must be a finite nonnegative number')
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError('time_s must be a finite nonnegative number')
        c, t = self.config, float(time_s)
        n, positions = c.angular_segments, []
        circle = tuple((math.cos(a), math.sin(a)) for a in self._angles)
        inner = tuple(self._impact_radius(a, t) for a in self._angles)
        base_y = tuple(self._surface_height(r, a, t, 0.)
                       for r, a in zip(inner, self._angles))
        for i in range(c.pool_rings+1):
            u = (i/c.pool_rings)**1.45
            for j, ((dx, dz), theta) in enumerate(zip(circle, self._angles)):
                outer = min(c.pool_width/(2*abs(dx)) if abs(dx)>1e-12 else math.inf,
                            c.pool_length/(2*abs(dz)) if abs(dz)>1e-12 else math.inf)
                r = inner[j]+u*(outer-inner[j])
                positions.append((r*dx, self._surface_height(r, theta, t, u), r*dz))
        omega = self._omega0
        for i in range(1, c.jet_rings+1):
            s = (i/c.jet_rings)**1.5
            y = c.fall_height*s
            speed = math.sqrt(c.inlet_speed*c.inlet_speed+2*9.81*(c.fall_height-y))
            travel = (speed-c.inlet_speed)/9.81
            flow_radius = c.nozzle_radius*math.sqrt(c.inlet_speed/speed)
            spread = math.exp(-y/.075)
            # t - travel(y) follows a parcel released at the fixed nozzle.
            phase = omega*(t-travel)
            center_x = .008*math.sin(math.pi*s)*math.sin(2*phase)
            center_z = .006*math.sin(math.pi*s)*math.cos(3*phase)
            for j, ((dx, dz), theta) in enumerate(zip(circle, self._angles)):
                radius = flow_radius+(inner[j]-flow_radius)*spread
                radius *= 1+.045*math.sin(math.pi*s)*(
                    .75*math.sin(5*phase+2*theta)
                    +.25*math.sin(self._secondary_omega*(t-travel)+theta))
                positions.append((center_x+radius*dx,
                                  y+(1-s)*base_y[j], center_z+radius*dz))
        outer_start = c.pool_rings*n
        positions.extend((positions[outer_start+j][0], -c.pool_depth, positions[outer_start+j][2]) for j in range(n))
        positions.extend(((0., c.fall_height, 0.), (0., -c.pool_depth, 0.)))
        positions = tuple(tuple(_f32(v) for v in p) for p in positions)
        normals = _normals(positions, self._triangles)
        low = tuple(min(p[i] for p in positions) for i in range(3))
        high = tuple(max(p[i] for p in positions) for i in range(3))
        return WaterMeshData(positions, normals, self._triangles, low, high, t)

    def write_frame_assets(self, time_s, frame_index):
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError('frame_index must be a nonnegative integer')
        data = self.geometry_at(time_s)
        digest = data.as_triangle_mesh().source_sha256
        name = f'water_{frame_index:06d}_{digest[:16]}'
        mesh = write_mesh(self.root/'water', name, data.positions, data.normals, data.triangles)
        return FallingWaterFrameAssets(mesh, data, self.static_meshes)


def build_falling_water_geometry(root, config=FallingWaterConfig()):
    """Build a provider. No file is written until assets are requested."""
    return FallingWaterGeometry(root, config)


def run_cpu_checks(root):
    """Fast topology/export/absolute-time continuity checks; no native backend."""
    import time
    start = time.perf_counter()
    provider = build_falling_water_geometry(root)
    times = (0., .2, .6, 2., 5., 9.999)
    records, snapshots = [], []
    for t in times:
        data = provider.geometry_at(t)
        report = validate_dielectric_boundary(data.as_triangle_mesh())
        assert report.closed and report.component_count == 1
        assert report.signed_volume_m3 > 0
        snapshots.append(data)
        records.append({'time_s': t, 'vertices': len(data.positions),
                        'triangles': len(data.triangles), 'closed': report.closed,
                        'components': report.component_count,
                        'volume_m3': report.signed_volume_m3,
                        'bounds': (data.bounds_low, data.bounds_high)})
    assert len({len(d.positions) for d in snapshots}) == 1
    assert all(d.triangles == snapshots[0].triangles for d in snapshots)
    # Seeking backwards/repeating a time must not depend on animation history.
    assert provider.geometry_at(.2) == snapshots[1]
    assert snapshots[0].positions != snapshots[1].positions
    assert snapshots[0].positions != snapshots[3].positions
    t, dt = .371, 1e-4
    a, b, d = (provider.geometry_at(x) for x in (t, t+dt, t+dt/2))
    step = max(math.dist(p,q) for p,q in zip(a.positions,b.positions))
    half = max(math.dist(p,q) for p,q in zip(a.positions,d.positions))
    assert 0 < step < .001 and .40 < half/step < .60
    # Boundary and source stay fixed in world space while the interior moves.
    c = provider.config
    for data in snapshots:
        top_start = (c.pool_rings+c.jet_rings)*c.angular_segments
        assert all(p[1] == _f32(c.fall_height) for p in data.positions[top_start:top_start+c.angular_segments])
        outer = data.positions[c.pool_rings*c.angular_segments:(c.pool_rings+1)*c.angular_segments]
        assert all(p[1] == 0. for p in outer)
    exported = provider.write_frame_assets(.371, 11)
    loaded = load_mesh(exported.water)
    actual = validate_dielectric_boundary(loaded)
    assert loaded.positions == a.positions and loaded.triangles == a.triangles
    assert actual.valid and len(exported.static_meshes) == 5
    for mesh in exported.static_meshes:
        assert validate_dielectric_boundary(load_mesh(mesh)).valid
    return {'scope': 'CPU analytic geometry, actual Phymeo glTF loader; no GPU/render',
            'passed': True, 'samples': records, 'dt_s': dt,
            'max_vertex_step_m': step, 'half_step_ratio': half/step,
            'actual_gltf_sha256': loaded.source_sha256,
            'wave_modes': [{'wavenumber_m_inv': k, 'omega_rad_s': w, 'amplitude_m': a}
                           for k, w, a in provider._wave_modes],
            'nominal_period_is_not_a_loop': snapshots[0].positions != snapshots[3].positions,
            'wall_s': time.perf_counter()-start,
            'limitations': ['Imposed steady inflow, not a CFD or conserved-volume solver',
                            'No breaking sheets, foam or free droplets',
                            'Native static upload requires new assets/owners or consecutive-time banks',
                            'Manifold checks do not prove global self-intersection absence']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True,
                        help='CPU check assets/report directory')
    args = parser.parse_args()
    result = run_cpu_checks(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'cpu-check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
