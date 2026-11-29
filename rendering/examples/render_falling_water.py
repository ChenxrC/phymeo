"""Native falling-water captures, using authored geometry rather than a fluid solver.

Run with PYTHONPATH=rendering/src. Start with --mode prepare (CPU only), then
--mode probe --library <DLL> --shader-directory <bundle>. --mode compare records
two seconds twice, changing ONLY camera samples 1 -> --camera-samples; --mode
film records ten seconds from the same camera. There is no optical compositor,
denoiser, interpolation, time remapping, or fake reflection in this example.
Optional --render-profile full-sliced requests GGX/full-footprint + GUIDE64 and
positive camera partitioning; its water still has the original roughness zero.
Start with --mode probe3 for three real consecutive frames and measured costs.
This opt-in candidate requires a separately GPU-validated new native product;
default baseline preserves the historical B2 configuration and single-frame API.
Lighting uses diffuse SH/specular HDR IBL without direct lamps or area panels.
Environment occlusion is not traced; dielectric rays still intersect the scene.

The current public resident API uploads immutable meshes once. A bank contains
successive, distinct absolute-time meshes; each owner serves at most that bank.
Inactive meshes are disjoint and enclosed inside an opaque underground solid.
Single-frame probes default to one phase. Film and comparison captures use up to 48 phases per bank. Before relying on a larger bank, compare probe
HDR/plane hashes with bank=1 at the same absolute time. That finite comparison
and CPU bounds do not prove arbitrary future paths cannot leak phases.
"""
from dataclasses import asdict, replace
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time
import traceback
import uuid

import numpy as np
from PIL import Image

from _dielectric_scene import box, write_mesh
from _panda_scene import look_at
from falling_water_geometry import FallingWaterConfig, build_falling_water_geometry
from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.cameras import Camera
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene
from phymeo_rendering.studio import StudioLighting


SCHEMA = 'phymeo-native-falling-water-v1'
WATER_ID = 1000
HDR_STRENGTH = .075  # Workshop peak 1072 -> 80.4, within the native 100-unit limit.
# Provider Y-up -> the native HDR convention Z-up, with a proper rigid rotation.
AUTHOR_TO_WORLD = Pose(orientation_xyzw=(math.sqrt(.5), 0., 0., math.sqrt(.5)))
EYE, TARGET = (1.7, 1.15, 3.6), (0., .82, 0.)
VERTICAL_FOV = 46.


def scene_config():
    return FallingWaterConfig(nozzle_radius=.10, inlet_speed=3., impact_radius=.19)


def world(v):
    return (float(v[0]), -float(v[2]), float(v[1]))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def product_identity(library, shaders):
    records = {p.name: digest(p.read_bytes()) for p in sorted(shaders.glob('*.spv'))}
    if not library.is_file() or not records:
        raise ValueError('provide an existing native DLL and its actual SPIR-V bundle')
    return dict(library=str(library), library_sha256=digest(library.read_bytes()),
                shader_directory=str(shaders), shader_sha256=records)


def decorations(root, depth):
    """Real local reference objects and broad pool-floor seams for R/T cues."""
    definitions = [
        ('ground', (-25., -20., -25.), (25., -depth-.04, 25.), 'paving'),
        ('red-post', (-1.48, .1, -1.08), (-1.24, 1.0, -.84), 'red'),
        ('red-post-band-low', (-1.489, .30, -1.089), (-1.231, .43, -.831), 'ivory'),
        ('red-post-band-high', (-1.489, .72, -1.089), (-1.231, .85, -.831), 'ivory'),
        ('gold-post', (1.18, .1, -1.10), (1.42, .74, -.86), 'gold'),
        ('gold-post-band', (1.171, .43, -1.109), (1.429, .56, -.851), 'charcoal'),
        ('feed-foot', (-.22, .0, -2.10), (.22, .16, -1.67), 'steel'),
        ('feed-support', (-.065, .12, -1.97), (.065, 2.31, -1.82), 'steel'),
        ('feed-pipe', (-.145, 2.15, -1.88), (.145, 2.30, .145), 'steel'),
        # The square bore clears the exact .10m circular nozzle and exposes the jet.
        ('outlet-left', (-.145, 1.965, -.145), (-.115, 2.18, .145), 'steel'),
        ('outlet-right', (.115, 1.965, -.145), (.145, 2.18, .145), 'steel'),
        ('outlet-back', (-.115, 1.965, -.145), (.115, 2.18, -.115), 'steel'),
        ('outlet-front', (-.115, 1.965, .115), (.115, 2.18, .145), 'steel'),
    ]
    # Visible at the true bottom through the water, not drawn onto a video.
    for i, x in enumerate((-.9, 0., .9)):
        definitions.append((f'seam-x-{i}', (x-.016, -depth+.003, -1.2),
                            (x+.016, -depth+.007, 1.2), 'charcoal'))
    for i, z in enumerate((-.6, .6)):
        definitions.append((f'seam-z-{i}', (-1.7, -depth+.003, z-.016),
                            (1.7, -depth+.007, z+.016), 'charcoal'))
    meshes, instances = [], []
    for i, (name, low, high, material) in enumerate(definitions):
        mesh = box(root, name, low, high)
        meshes.append(mesh)
        instances.append(Instance(i+1, mesh.id, material, name, AUTHOR_TO_WORLD))
    return meshes, instances


def _grout_f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def _grout_rectangles():
    return [(_grout_f32(x-.016),_grout_f32(x+.016),_grout_f32(-1.2),_grout_f32(1.2)) for x in (-.9,0.,.9)]+[
        (_grout_f32(-1.7),_grout_f32(1.7),_grout_f32(z-.016),_grout_f32(z+.016)) for z in (-.6,.6)]


def _grout_union(root,depth):
    """Exact union of the old five FP32 rectangular prisms, with hard normals.

    The old top/bottom heights, colour and footprint are retained. An occupied
    rectilinear cell contributes one top and bottom; side faces exist only on
    the union's exterior. Positions are welded within each hard-normal group;
    topology validation also welds equal positions across normal seams.
    """
    rects=_grout_rectangles()
    xs=sorted({v for r in rects for v in r[:2]})
    zs=sorted({v for r in rects for v in r[2:]})
    occupied=set()
    for i in range(len(xs)-1):
        for j in range(len(zs)-1):
            x,z=(xs[i]+xs[i+1])/2,(zs[j]+zs[j+1])/2
            if any(a<x<b and c<z<d for a,b,c,d in rects):occupied.add((i,j))
    bottom,top=_grout_f32(-depth+.003),_grout_f32(-depth+.007)
    positions,normals,faces=[],[],[]
    vertices={}

    def vertex(p,n):
        key=(p,n)
        if key not in vertices:
            vertices[key]=len(positions);positions.append(p);normals.append(n)
        return vertices[key]

    def quad(points,normal):
        a,b,c,d=[vertex(p,normal) for p in points]
        faces.extend(((a,b,c),(a,c,d)))

    for i,j in sorted(occupied):
        a,b,c,d=(xs[i],zs[j]),(xs[i],zs[j+1]),(xs[i+1],zs[j+1]),(xs[i+1],zs[j])
        quad(tuple((x,top,z) for x,z in (a,b,c,d)),(0,1,0))
        quad(tuple((x,bottom,z) for x,z in (a,d,c,b)),(0,-1,0))
        for p,q,neighbor,normal in ((a,b,(i-1,j),(-1,0,0)),(b,c,(i,j+1),(0,0,1)),
                                    (c,d,(i+1,j),(1,0,0)),(d,a,(i,j-1),(0,0,-1))):
            if neighbor not in occupied:
                quad(((p[0],bottom,p[1]),(q[0],bottom,q[1]),
                      (q[0],top,q[1]),(p[0],top,p[1])),normal)
    mesh=write_mesh(root,'pool_grout_union',positions,normals,faces)
    return mesh


def make_bank(provider, root, indices, fps, *, include=None):
    """Build once; per-frame only public rigid node poses change."""
    assets = [provider.write_frame_assets(index/fps, index) for index in indices]
    depth = provider.config.pool_depth
    meshes, instances = decorations(root/'decorations', depth)
    for mesh in assets[0].static_meshes:
        meshes.append(mesh)
        instances.append(Instance(100+len(instances), mesh.id, 'stone', mesh.id, AUTHOR_TO_WORLD))
    materials = (
        Material('paving', (.075, .095, .11), 0., .85),
        Material('stone', (.37, .41, .39), 0., .8),
        Material('ivory', (.93, .91, .82), 0., .6),
        Material('charcoal', (.018, .024, .028), 0., .7),
        Material('red', (.65, .035, .018), 0., .35),
        Material('gold', (.78, .46, .055), .1, .35),
        Material('steel', (.55, .59, .61), .55, .28),
        DielectricMaterial('water', (1., 1., 1.), 0., 0., ior=1.333,
            attenuation_color=(.62, .88, .96), attenuation_distance=2.),
    )
    parked, parked_bounds = {}, []
    for slot, (index, asset) in enumerate(zip(indices, assets)):
        if include is not None and index != include:
            continue
        node = f'water-{index}'
        meshes.append(asset.water)
        instances.append(Instance(WATER_ID+index, asset.water.id, 'water', node, AUTHOR_TO_WORLD))
        # Keep inactive phases underground and forward of the camera near plane.
        # Their bounds then take the existing fast clipping path.
        shift = ((slot % 4 - 1.5)*4.5, -5. - 4.*(slot//12), -18. + 4.*((slot//4) % 3))
        low, high = np.array(asset.geometry.bounds_low)+shift, np.array(asset.geometry.bounds_high)+shift
        if not (np.all(low > (-25., -20., -25.)) and np.all(high < (25., -depth-.04, 25.))):
            raise ValueError('inactive water bounds escape the opaque enclosure')
        for other_low, other_high in parked_bounds:
            if not np.any((high < other_low) | (other_high < low)):
                raise ValueError('inactive water bounding boxes overlap')
        parked_bounds.append((low, high))
        parked[node] = Pose(world(shift))
    key = 'falling-water-' + digest(json.dumps(dict(indices=indices, include=include,
        config=asdict(provider.config)), sort_keys=True).encode())[:18]
    scene = VisualScene(key, tuple(meshes), materials, tuple(instances), ())
    # Preserve non-grout IDs and order, including the static basin and water.
    old_ids = {mesh.id for mesh in scene.meshes if mesh.id.startswith('seam-')}
    grout = _grout_union(Path(root)/'clean-grout', depth)
    old = next(instance for instance in scene.instances if instance.mesh_id in old_ids)
    grout_instance = Instance(old.id, grout.id, old.material_id, grout.id, old.local_pose)
    scene = replace(scene, key=scene.key+'-hdr-clean-grout',
        meshes=tuple(mesh for mesh in scene.meshes if mesh.id not in old_ids)+(grout,),
        instances=tuple(instance for instance in scene.instances if instance.mesh_id not in old_ids)+(grout_instance,))
    return scene, parked, assets


def exposure(scene, parked, index, args):
    key = FrameKey(scene.key, 'authored-falling-water', 0, index, index, 'authored')
    active = f'water-{index}'
    nodes = tuple(NodePose(node, Pose() if node == active else parked.get(node, Pose()))
                  for node in dict.fromkeys(i.node_id for i in scene.instances))
    frame = SceneFrame(key, index/args.fps, nodes)
    focal = .5*args.height/math.tan(math.radians(VERTICAL_FOV)/2)
    camera = Camera('fixed-low-angle', key, look_at(world(EYE), world(TARGET), (0., 0., 1.)),
        args.width, args.height, focal, focal, args.width/2, args.height/2, .02, 100.)
    return frame, camera


def backend(args, camera_samples):
    # Importing this example / CPU preparation does not initialize Vulkan.
    from phymeo_rendering.backends.native import NativeBackend
    environment = RadianceEnvironment(str(args.hdr), digest(args.hdr.read_bytes()),
                                     strength=args.hdr_strength, yaw_degrees=20., face_size=128)
    full = getattr(args, 'render_profile', 'baseline') == 'full-sliced'
    extra = dict(dielectric_accumulation=True, dielectric_guides=True, dielectric_adaptive=False,
        texture_filtering='footprint', texture_field_samples=16, texture_field_sampling='stratified',
        dielectric_tile_size=args.tile_size,
        dielectric_camera_samples_per_submit=args.samples_per_submit) if full else {}
    return NativeBackend(library_path=args.library, shader_directory=args.shader_directory,
        device_index=args.device_index, resident=True, validation=True,
        shadow_mode='ray_query', linear_output=True, dielectric_mode='ggx' if full else 'smooth',
        dielectric_max_events=args.max_events, dielectric_samples=args.samples,
        dielectric_camera_samples=camera_samples, dielectric_smooth_normals=args.smooth_normals,
        dielectric_seed=args.seed, exposure=args.exposure, display_transform='pbr-neutral',
        studio=StudioLighting(center_m=(0., 0., .8), scale_m=2., panel_strength=0.,
                              environment_radiance=.25, environment_map=environment), **extra)


def capture(owner, scene, parked, index, args):
    frame, camera = exposure(scene, parked, index, args)
    begin = time.perf_counter()
    result = owner.capture(frame, CaptureRequest(camera, RenderPath.RASTER, tuple(Channel)))
    planes = {p.channel: p.data for p in result.planes}
    full = getattr(args, 'render_profile', 'baseline') == 'full-sliced'
    raw = owner.read_linear_batch() if full else owner.read_linear_frame()
    guide = None
    if full:
        # A different absolute frame/state resets accumulation. No temporal mix.
        mean = owner.read_linear_mean()
        guide = owner.read_denoising_guides(accumulated=False)
        for name, read in (('raw', raw), ('mean', mean), ('guide64', guide)):
            if ((read.get('width'), read.get('height')) != (args.width, args.height)
                    or read.get('frame_key') != asdict(frame.key) or read.get('time_s') != frame.time_s
                    or read.get('batch_index') != 0 or read.get('rgb_history_batches') != 1
                    or read.get('batches') != 1):
                raise RuntimeError('full-sliced readback is not this single accepted motion state: '+name)
        if raw['data'] != mean['data']:
            raise RuntimeError('new motion state retained an older HDR mean')
        if guide.get('format') != 'DIELECTRIC_GUIDES64F32_LE' or guide.get('record_stride') != 64:
            raise RuntimeError('full-sliced requires actual GUIDE64, not legacy guide reinterpretation')
        g = np.frombuffer(guide['data'], '<f4').reshape(args.height, args.width, 16)
        if (not np.isfinite(g).all() or np.max(np.abs(g[...,3]+g[...,8:13].sum(axis=-1)-1)) > 2e-4
                or np.any(g[...,13:] != 0)):
            raise RuntimeError('actual GUIDE64 outcomes/coverage are invalid')
    values = np.frombuffer(raw['data'], '<f4').reshape(args.height, args.width, 4)
    if not np.isfinite(values).all() or np.any(values[..., :3] < 0):
        raise RuntimeError('native radiance is invalid')
    device = owner.diagnostics()['device']
    status = device.get('resident_dielectric_info') or {}
    if full:
        fp, mf = device.get('resident_footprint_info') or {}, device.get('resident_dielectric_microfacet_info') or {}
        schedule = device.get('resident_work_schedule_info') or {}
        if (status.get('counters_valid') is not True or not fp.get('valid') or fp.get('fatal_flags') != 0
                or not mf.get('valid') or mf.get('numerical_failure') != 0
                or schedule.get('camera_samples_per_submit') != args.samples_per_submit or schedule.get('valid') != 1):
            raise RuntimeError('full-sliced actual native status/configuration is not valid')
    if status.get('fatal_flags', 0):
        raise RuntimeError(f'native transport rejected the frame: {status}')
    row = dict(index=index, time_s=frame.time_s, capture_seconds=time.perf_counter()-begin,
        frame_key=asdict(frame.key), camera_pose=asdict(camera.world_pose),
        phase_instance_id=WATER_ID+index,
        plane_sha256={channel.value: digest(data) for channel, data in planes.items()},
        linear_sha256=digest(raw['data']), native_status=status)
    if full:
        row.update(render_profile='full-sliced', readback_method='read_linear_batch; mean verified identical at reset',
            one_independent_batch_per_motion_state=True,
            linear_metadata={k:v for k,v in raw.items() if k!='data'},
            guide64_sha256=digest(guide['data']), guide64_metadata={k:v for k,v in guide.items() if k!='data'},
            work_schedule=device['resident_work_schedule_info'], footprint=fp, microfacet=mf)
    return planes, values, row


def encoder(output, args, count):
    return subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{args.width}x{args.height}',
        '-r', str(args.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'medium',
        '-crf', '18', '-threads', '2', '-pix_fmt', 'yuv420p', '-frames:v', str(count),
        '-movflags', '+faststart', str(output)], stdin=subprocess.PIPE)


def capture_output_folder(requested, *, reserve=True):
    """Reuse prepared assets and isolate simultaneous or repeated recordings."""
    requested = Path(requested)
    requested.mkdir(parents=True, exist_ok=True)
    markers = ('.capture-started', 'completed.json', 'receipt.json', 'failure.json',
               'frames.jsonl', 'native-falling-water.mp4')
    folders = (requested, *(p for p in requested.iterdir() if p.is_dir() and p.name != 'assets'))
    occupied = any(any((folder/name).is_file() for name in markers)
                   or any(folder.glob('native-falling-water*.pending.mp4')) for folder in folders)
    if not occupied:
        if not reserve:
            return requested
        try:
            (requested/'.capture-started').touch(exist_ok=False)
            return requested
        except FileExistsError:
            pass  # Another invocation acquired this directory after the scan.
    actual = requested/('attempt-'+uuid.uuid4().hex)
    actual.mkdir()
    if reserve:
        (actual/'.capture-started').touch(exist_ok=False)
    print(json.dumps(dict(previous_capture_preserved=str(requested), output_directory=str(actual))), flush=True)
    return actual


def run_variant(args, provider, indices, camera_samples, label):
    folder = capture_output_folder(args.output/label)
    movie = folder/'native-falling-water.mp4'
    pending = folder/('native-falling-water.'+uuid.uuid4().hex+'.pending.mp4')
    receipt = folder/'receipt.json'
    process = None
    records, owners = [], []
    started = time.perf_counter()
    try:
        process = encoder(pending, args, len(indices)) if len(indices) > 1 else None
        with (folder/'frames.jsonl').open('w', encoding='utf-8') as stream:
            for start in range(0, len(indices), args.bank_size):
                bank = indices[start:start+args.bank_size]
                resident_indices = (list(range(bank[0], bank[0]+args.bank_size))
                                    if args.mode in ('probe', 'probe3') else bank)
                scene, parked, assets = make_bank(provider, args.output/'assets', resident_indices, args.fps)
                begin = time.perf_counter(); owner = backend(args, camera_samples).open_scene(scene)
                setup = time.perf_counter()-begin
                owner_row = dict(indices=bank, setup_seconds=setup, close_succeeded=False)
                owners.append(owner_row)
                try:
                    for index in bank:
                        planes, values, row = capture(owner, scene, parked, index, args)
                        if process is not None:
                            process.stdin.write(planes[Channel.RGB])
                        if index in (indices[0], indices[len(indices)//2], indices[-1]):
                            Image.frombytes('RGB', (args.width, args.height), planes[Channel.RGB]).save(folder/f'frame-{index:04d}.png')
                            ids = np.frombuffer(planes[Channel.INSTANCE_ID], '<u4').reshape(args.height, args.width)
                            np.savez_compressed(folder/f'frame-{index:04d}.npz', linear_rgba=values, instance_id=ids)
                            if getattr(args, 'render_profile', 'baseline') == 'full-sliced':
                                guide = owner.read_denoising_guides(accumulated=False)
                                if digest(guide['data']) != row['guide64_sha256']:
                                    raise RuntimeError('representative GUIDE64 changed without a capture')
                                np.savez_compressed(folder/f'guides-{index:04d}.npz',
                                    guides64=np.frombuffer(guide['data'], '<f4').reshape(args.height,args.width,16))
                            row['visible_water_first_boundary_pixels'] = int(np.count_nonzero(ids == WATER_ID+index))
                        records.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                        print(json.dumps(dict(variant=label, accepted=len(records), total=len(indices), **row)), flush=True)
                        if args.max_wall_seconds is not None and time.perf_counter()-started > args.max_wall_seconds:
                            raise TimeoutError('optional wall-time limit reached; partial capture is retained')
                    owner_row['before_close'] = owner.diagnostics()
                except BaseException as error:
                    owner_row['capture_error'] = repr(error)
                    try:
                        owner_row['failure_diagnostics'] = owner.diagnostics()
                    except BaseException as diagnostic_error:
                        owner_row['diagnostics_error'] = repr(diagnostic_error)
                    raise
                finally:
                    try:
                        owner.close()
                        owner_row['close_succeeded'] = True
                        owner_row['after_close'] = owner.diagnostics()
                    except BaseException as close_error:
                        owner_row['close_error'] = repr(close_error)
                        raise
        if process is not None:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError('ffmpeg encoding failed')
            subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(pending), '-f', 'null', '-'], check=True)
            video = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
                '-show_entries', 'stream=width,height,nb_read_frames,r_frame_rate:format=duration,size',
                '-of', 'json', str(pending)]))
            if int(video['streams'][0]['nb_read_frames']) != len(indices):
                raise RuntimeError('decoded movie frame count differs from actual native captures')
        else:
            video = None
        result = dict(completed=True, camera_samples=camera_samples, frames=len(records),
            output_directory=str(folder),
            seconds=len(records)/args.fps, wall_seconds=time.perf_counter()-started,
            movie=str(movie) if process is not None else None, decoded_video=video,
            owners=owners, records=records)
        if args.mode == 'probe':
            result['ten_second_cost_estimate_seconds'] = (math.ceil(10*args.fps/args.bank_size)
                *owners[0]['setup_seconds'] + 10*args.fps*records[0]['capture_seconds'])
            result['cost_estimate_scope'] = 'one measured setup/capture; not a throughput or stability guarantee'
        if args.mode == 'probe3':
            setup = sum(row['setup_seconds'] for row in owners)/len(owners)
            captures = sum(row['capture_seconds'] for row in records)/len(records)
            result.update(three_real_frame_cost_probe=True,
                mean_setup_seconds=setup, mean_capture_and_primary_readback_seconds=captures,
                ten_second_cost_estimate_seconds=math.ceil(10*args.fps/args.bank_size)*setup+10*args.fps*captures,
                cost_estimate_scope='three actual frames only; excludes encoder/representative IO; same bank size projection, no stability/throughput guarantee')
        dump(receipt, result)
        if process is not None:
            pending.replace(movie)  # Last step: only complete, decoded video is published.
        return result
    except BaseException as error:
        receipt.unlink(missing_ok=True)
        dump(folder/'failure.json', dict(completed=False, accepted_frames=len(records), owners=owners,
            error=repr(error), traceback=traceback.format_exc(), rgb_published_as_complete=False,
            pending_movie=str(pending) if process is not None else None))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.kill(); process.wait()
        if process is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except OSError:
                pass  # The failed/killed encoder may already have closed its pipe.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('prepare', 'probe', 'probe3', 'compare', 'film'), default='probe')
    parser.add_argument('--render-profile', choices=('baseline', 'full-sliced'), default='baseline',
                        help='baseline keeps B2; full-sliced is opt-in GGX/full footprint/guide64')
    parser.add_argument('--samples-per-submit', type=int, default=2, help='full-sliced only; strictly between zero and camera samples')
    parser.add_argument('--tile-size', type=int, choices=(16,32,64), default=64, help='full-sliced scheduling only')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--shader-directory', type=Path)
    parser.add_argument('--hdr', type=Path, default=Path(__file__).parent/'materials/university_workshop_1k.hdr')
    parser.add_argument('--hdr-strength', type=float, default=HDR_STRENGTH)
    parser.add_argument('--product-label', default='stable-baseline-preview',
                        help='descriptive only; this example does not certify a C10 safety fix')
    parser.add_argument('--device-index', type=int, default=1)
    parser.add_argument('--width', type=int, default=960); parser.add_argument('--height', type=int, default=540)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--bank-size', type=int, help='phases per scene; default 48 for film/compare and 1 for prepare/probe')
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--camera-samples', type=int, choices=(4, 16, 64), default=4)
    parser.add_argument('--smooth-normals', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-events', type=int, default=24)
    parser.add_argument('--exposure', type=float, default=4.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-wall-seconds', type=float)
    args = parser.parse_args()
    if args.bank_size is None:
        args.bank_size = 48 if args.mode in ('film', 'compare') else (3 if args.mode == 'probe3' else 1)
    if (args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2 or args.fps < 1
            or args.start_frame < 0 or not 1 <= args.bank_size <= 48):
        parser.error('positive even dimensions/fps, nonnegative start-frame and bank-size 1..48 required')
    if args.render_profile == 'full-sliced':
        if args.mode == 'compare':
            parser.error('full-sliced does not silently change the legacy C1 comparison: use baseline compare or separate same-optics runs')
        if not 0 < args.samples_per_submit < args.camera_samples:
            parser.error('full-sliced samples-per-submit must be positive and less than camera-samples; no clamping')
        if args.product_label == 'stable-baseline-preview':args.product_label = 'full-sliced-unvalidated-candidate'
    if args.camera_samples*args.samples > 256 or not 1 <= args.samples <= 64:
        parser.error('require samples 1..64 and camera_samples*samples <= 256')
    if not 2 <= args.max_events <= 32 or not 0 <= args.seed <= 2**32-1 or args.device_index < 0:
        parser.error('max-events 2..32, uint32 seed and nonnegative device-index required')
    if not math.isfinite(args.exposure) or args.exposure <= 0:
        parser.error('exposure must be finite and positive')
    if not math.isfinite(args.hdr_strength) or not 0 <= args.hdr_strength <= 64:
        parser.error('hdr-strength must be finite in [0,64] and fit the HDR peak limit')
    if args.max_wall_seconds is not None and (not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0):
        parser.error('optional max-wall-seconds must be finite and positive')
    args.output = capture_output_folder(args.output.resolve(), reserve=args.mode != 'prepare')
    args.hdr = args.hdr.resolve()
    provider = build_falling_water_geometry(args.output/'assets'/'water', scene_config())
    count = 3 if args.mode == 'probe3' else 1 if args.mode in ('prepare', 'probe') else args.fps*(2 if args.mode == 'compare' else 10)
    indices = list(range(args.start_frame, args.start_frame+count))
    resident_indices = list(range(args.start_frame, args.start_frame+args.bank_size))
    scene, parked, assets = make_bank(provider, args.output/'assets', resident_indices, args.fps)
    plan = dict(schema=SCHEMA, mode=args.mode, product_label=args.product_label,
        producer_source_sha256=digest(Path(__file__).read_bytes()), geometry_config=asdict(provider.config),
        render_profile=args.render_profile,
        profile_scope=('GGX/full stratified footprint, guide64, positive camera partition; unchanged original water roughness=0; no new-quality claim'
                       if args.render_profile=='full-sliced' else 'historical B2 smooth single-frame path'),
        requested_samples_per_submit=args.samples_per_submit if args.render_profile=='full-sliced' else None,
        authored_animation='analytic mesh deformation, not a fluid dynamics simulation',
        fixed_camera_author_y_up=dict(eye=EYE, target=TARGET, vertical_fov_degrees=VERTICAL_FOV, pool_grazing_degrees=math.degrees(math.atan2(EYE[1], math.hypot(EYE[0], EYE[2])))),
        author_to_world='(x,y,z) -> (x,-z,y), rigid +90deg X; HDR world-Z-up',
        comparison_only_change=dict(before_camera_samples=1, after_camera_samples=args.camera_samples),
        geometry_times_s=[i/args.fps for i in indices], fps=args.fps, output_frames=count,
        bank_size=args.bank_size, estimated_owner_count=math.ceil(count/args.bank_size)*(2 if args.mode == 'compare' else 1),
        resident_geometry='successive absolute times, no phase loop or vertex interpolation',
        reflection='native smooth dielectric Fresnel rays intersect real banded posts/scene and HDR; no post optical effects',
        inactive_isolation='disjoint bounded volumes inside closed opaque ground; bank1 has no inactive volume',
        first_bank_triangles=sum(len(a.geometry.triangles) for a in assets),
        hdr=dict(path=str(args.hdr), sha256=digest(args.hdr.read_bytes()), strength=args.hdr_strength, yaw_degrees=20.),
        options={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        gpu_executed=False, completion_claim=False)
    dump(args.output/'plan.json', plan)
    if args.mode == 'prepare':
        print(json.dumps(plan, indent=2)); return
    if args.library is None:
        parser.error('--library is required for actual native capture; --mode prepare is CPU-only')
    args.library = args.library.resolve()
    args.shader_directory = (args.shader_directory or args.library.parent).resolve()
    if not args.hdr.is_file() or (count > 1 and any(shutil.which(p) is None for p in ('ffmpeg', 'ffprobe'))):
        parser.error('existing HDR and ffmpeg/ffprobe for video export required')
    plan['product'] = product_identity(args.library, args.shader_directory)
    dump(args.output/'plan.json', plan)
    results = []
    for samples, label in ([(1, 'before-camera1'), (args.camera_samples, f'after-camera{args.camera_samples}')]
                           if args.mode == 'compare' else [(args.camera_samples, args.mode)]):
        results.append(run_variant(args, provider, indices, samples, label))
    dump(args.output/'completed.json', dict(schema=SCHEMA, completed=True, plan=plan, variants=results,
        limitation='Finite sampled authored water geometry; baseline preview label is not C10 corrected-version evidence.'))


if __name__ == '__main__':
    main()
