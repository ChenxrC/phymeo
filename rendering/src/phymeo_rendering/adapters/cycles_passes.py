"""Capture scene-linear Cycles reflection layers for offline specular filtering.

Configure a dedicated render scene (this replaces its compositor). Mesh object
indices are assigned deterministically and must remain stable through a shot.
For node materials whose surface is a Principled BSDF, the base roughness AOV
follows the evaluated shader input. Other shader graphs get a guide of 1.0.
Non-node materials and the world use the Cycles default for an unwritten AOV.
"""
import json
from pathlib import Path
import numpy as np


def configure_specular_capture(scene, directory, *, replace_compositor=False, reindex_objects=False,
                              raw_direct=False, object_cryptomatte=False):
    """Install a layered RGB EXR output and use the split-sum for opaque display.

    Use a dedicated scene and local single-user copies of its material data:
    this adds a roughness shader AOV and assigns IDs to unindexed meshes.
    Existing distinct positive IDs are preserved by default. If existing IDs
    represent groups, explicitly set reindex_objects=True on a dedicated copy
    to assign fresh unique rigid-surface IDs. Set
    replace_compositor=True only when discarding an existing tree is intended.
    The capture is for opaque, rigid, single-view scenes. Render Result alpha,
    transparent surfaces, skinned motion, and arbitrary material graphs require
    additional passes or a different capture adapter.

    Set raw_direct=True to also export the colored, scene-linear RawDirect
    and RawIndirect glossy lobes before denoising, denoising guides
    DenoisingAlbedo and DenoisingNormal, and OIDN-filtered SpatialIndirect.
    Set object_cryptomatte=True to capture six ranked object coverage samples
    per pixel in three 32-bit Cryptomatte layers, including lens blur.
    The original Beauty and Specular remain the joint-lobe OIDN baseline.
    To test temporal filtering of direct light before OIDN with matching
    spatial processing, use Residual + OIDN(filtered RawDirect + RawIndirect).
    For independently filtered lobes use Residual + SpatialIndirect +
    OIDN(filtered RawDirect), and compare to the same split without temporal
    filtering. OIDN of a sum is not the sum of separately denoised inputs.
    """
    import bpy

    if scene.render.engine != 'CYCLES':
        raise ValueError('Specular pass capture requires Cycles')
    if scene.use_nodes and scene.node_tree and len(scene.node_tree.nodes) and not replace_compositor:
        raise ValueError('scene already has a compositor; use a dedicated scene and replace_compositor=True')
    objects = sorted((obj for obj in scene.objects if obj.type == 'MESH'), key=lambda obj: obj.name)
    if len(objects) > 32767:
        raise ValueError('too many objects for the Cycles index pass')
    claimed = [o.pass_index for o in objects if o.pass_index > 0] if not reindex_objects else []
    occupied = set(claimed)
    if len(occupied) != len(claimed):
        raise ValueError('duplicate mesh pass indices; use a dedicated scene and reindex_objects=True')
    unused = iter(i for i in range(1, 32768) if i not in occupied)
    layer = scene.view_layers[0]
    if object_cryptomatte:
        layer.use_pass_cryptomatte_object = True
        layer.pass_cryptomatte_depth = 6
    for prop in ('use_pass_glossy_color', 'use_pass_glossy_direct',
                 'use_pass_glossy_indirect', 'use_pass_z', 'use_pass_normal',
                 'use_pass_position', 'use_pass_object_index'):
        setattr(layer, prop, True)
    # The compositor denoises the two independent noisy components separately.
    scene.cycles.use_denoising = False
    layer.cycles.denoising_store_passes = True
    attr = 'PhymeoRoughness'
    if layer.aovs.get(attr) is None:
        aov = layer.aovs.add()
        aov.name = attr
        aov.type = 'VALUE'
    materials = set()
    for obj in objects:
        if reindex_objects or obj.pass_index == 0:
            obj.pass_index = next(unused)
        materials.update(slot.material for slot in obj.material_slots if slot.material)
    for mat in materials:
        if not mat.use_nodes:
            continue
        tree = mat.node_tree
        node = next((n for n in tree.nodes if n.type == 'OUTPUT_AOV' and n.aov_name == attr), None)
        if node is None:
            node = tree.nodes.new('ShaderNodeOutputAOV')
            node.aov_name = attr
        out = tree.get_output_node('CYCLES')
        surf = out.inputs['Surface'] if out else None
        shader = surf.links[0].from_node if surf and surf.is_linked else None
        rough = shader.inputs['Roughness'] if shader and shader.type == 'BSDF_PRINCIPLED' else None
        if rough is not None and rough.is_linked:
            tree.links.new(rough.links[0].from_socket, node.inputs['Value'])
        else:
            node.inputs['Value'].default_value = rough.default_value if rough is not None else 1.0

    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new('CompositorNodeRLayers')
    layers.layer = layer.name
    src = layers.outputs

    def binary(op, a, b):
        node = tree.nodes.new('CompositorNodeMixRGB')
        node.blend_type = op
        node.inputs[0].default_value = 1
        node.use_clamp = False
        tree.links.new(a, node.inputs[1])
        tree.links.new(b, node.inputs[2])
        return node.outputs[0]

    def denoise(rgb):
        node = tree.nodes.new('CompositorNodeDenoise')
        tree.links.new(rgb, node.inputs['Image'])
        tree.links.new(src['Denoising Normal'], node.inputs['Normal'])
        tree.links.new(src['Denoising Albedo'], node.inputs['Albedo'])
        return node.outputs['Image']

    spec_raw = binary('MULTIPLY', binary('ADD', src['GlossDir'], src['GlossInd']), src['GlossCol'])
    spec = denoise(spec_raw)
    residual = denoise(binary('SUBTRACT', src['Image'], spec_raw))
    beauty = binary('ADD', residual, spec)
    display = tree.nodes.new('CompositorNodeComposite')
    tree.links.new(beauty, display.inputs['Image'])
    output = tree.nodes.new('CompositorNodeOutputFile')
    output.format.file_format = 'OPEN_EXR_MULTILAYER'
    output.format.color_depth = '32'
    output.format.exr_codec = 'ZIP'
    output.base_path = str(Path(directory) / 'capture-')
    output.layer_slots.clear()
    passes = [('Beauty', beauty), ('Specular', spec), ('Residual', residual),
              ('Position', src['Position']), ('Object', src['IndexOB']),
              ('Depth', src['Depth']), ('Normal', src['Normal']), ('Roughness', src[attr])]
    if raw_direct:
        direct = binary('MULTIPLY', src['GlossDir'], src['GlossCol'])
        indirect = binary('MULTIPLY', src['GlossInd'], src['GlossCol'])
        passes.extend([('RawDirect', direct), ('RawIndirect', indirect),
                       ('DenoisingAlbedo', src['Denoising Albedo']),
                       ('DenoisingNormal', src['Denoising Normal']),
                       ('SpatialIndirect', denoise(indirect))])
    if object_cryptomatte:
        bpy.context.view_layer.update()
        for name in ('CryptoObject00', 'CryptoObject01', 'CryptoObject02'):
            passes.append((name, src[name]))
    for name, socket in passes:
        output.layer_slots.new(name)
        tree.links.new(socket, output.inputs[-1])
    return objects


def read_object_coverage(path, object_name):
    """Read one object's fractional coverage from this adapter's 32-bit EXR.

    Requires the embedded Cycles object manifest and six retained ranks. A
    known object outside the crop returns zeros. An unknown name raises
    KeyError, preserving the distinction from a misspelled object name.
    """
    import OpenEXR

    with OpenEXR.File(str(path), separate_channels=True) as image:
        header = image.header()
        prefix = next((key[:-len('name')] for key, value in header.items()
                       if key.startswith('cryptomatte/') and key.endswith('/name')
                       and value == 'CryptoObject'), None)
        if prefix is None or prefix + 'manifest' not in header:
            raise ValueError('EXR lacks the embedded CryptoObject manifest')
        manifest = json.loads(header[prefix + 'manifest'])
        bits = int(manifest[object_name], 16)
        # Cycles manifests can contain the original Murmur hash. The on-pixel
        # float encoding reserves zero and all-ones exponents.
        if ((bits >> 23) & 255) in (0, 255):
            bits ^= 1 << 23
        channels = image.channels()
        coverage = np.zeros(channels['CryptoObject00.r'].pixels.shape, np.float32)
        for rank in ('CryptoObject00', 'CryptoObject01', 'CryptoObject02'):
            for ident, weight in (('r', 'g'), ('b', 'a')):
                ids = channels[f'{rank}.{ident}'].pixels
                if ids.dtype != np.float32:
                    raise ValueError('Cryptomatte requires 32-bit float ID channels')
                weights = channels[f'{rank}.{weight}'].pixels
                np.add(coverage, weights, out=coverage, where=(ids.view(np.uint32) == bits))
        return np.clip(coverage, 0, 1, out=coverage)


def camera_pose(scene, objects):
    """Snapshot rigid local-to-world and OpenGL-style world-to-clip matrices."""
    import bpy

    camera = scene.camera
    graph = bpy.context.evaluated_depsgraph_get()
    render = scene.render
    scale = render.resolution_percentage / 100
    w, h = int(render.resolution_x * scale), int(render.resolution_y * scale)
    camera = camera.evaluated_get(graph)
    if camera.data.type not in ('PERSP', 'ORTHO'):
        raise ValueError('rigid_screen_motion requires a perspective or orthographic camera')
    proj = camera.calc_matrix_camera(graph, x=w, y=h, scale_x=render.pixel_aspect_x,
                                     scale_y=render.pixel_aspect_y)
    view = camera.matrix_world.inverted()
    pose = dict(size=[w,h], world_to_clip=np.asarray(proj @ view).tolist(),
                world_to_camera=np.asarray(view).tolist(), projection=camera.data.type,
                world={str(o.pass_index):np.asarray(o.evaluated_get(graph).matrix_world).tolist() for o in objects})
    if render.use_border and render.use_crop_to_border:
        # Blender truncates the float32 border coordinates in lower-left
        # image space. EXR arrays are top-down; the projection stays full-frame.
        w32, h32 = np.float32(w), np.float32(h)
        pose['top_down_crop_xyxy'] = [
            int(w32 * np.float32(render.border_min_x)), h - int(h32 * np.float32(render.border_max_y)),
            int(w32 * np.float32(render.border_max_x)), h - int(h32 * np.float32(render.border_min_y))]
    return pose


def _crop_origin(pose, width, height):
    full_w, full_h = pose['size']
    rect = pose.get('top_down_crop_xyxy', [0, 0, full_w, full_h])
    if len(rect) != 4 or any(not isinstance(v, (int, np.integer)) for v in rect):
        raise ValueError('pose crop must contain four integer pixel edges')
    x0, y0, x1, y1 = rect
    if not (0 <= x0 < x1 <= full_w and 0 <= y0 < y1 <= full_h
            and x1 - x0 == width and y1 - y0 == height):
        raise ValueError('pose crop and pass dimensions must agree')
    return np.array([x0, y0], np.float32)


def rigid_screen_motion(position, object_id, current_pose, neighbor_pose, *, return_depth=False):
    """Project a rigid hit through its neighbor transform; return top-down XY pixel offsets.

    Input world position/ID passes and pose snapshots must refer to the same
    shot and stable rigid object identities. Sky, unavailable hits, and points
    behind the neighbor camera are returned as NaN for rejection by the caller.
    With return_depth=True also return the predicted neighbor camera-space Z
    (positive forward, in scene units). Orthographic snapshots require the
    world_to_camera matrix as well; clip.w by itself contains no depth.
    For cropped frames keep the original full sensor size in each pose's
    size field, and record half-open, top-down pixel edges in top_down_crop_xyxy.
    Both passes must cover the same number of pixels on the same size sensor.
    The origin of a moving crop is included in the returned displacement.
    """
    pos = np.asarray(position, dtype=np.float32)
    ids = np.asarray(object_id)
    height, width = ids.shape
    if pos.shape != (height,width,3) or current_pose['size'] != neighbor_pose['size']:
        raise ValueError('position, IDs and pose camera sizes must agree')
    full_w, full_h = current_pose['size']
    origin_delta = _crop_origin(current_pose, width, height) - _crop_origin(neighbor_pose, width, height)
    pixel_scale = np.array([.5*full_w, -.5*full_h], np.float32)
    dest = np.full((height,width,2),np.nan,np.float32)
    pred_z = np.full((height,width),np.nan,np.float32) if return_depth else None
    view = np.asarray(neighbor_pose['world_to_clip'],np.float64)
    previous = np.asarray(current_pose['world_to_clip'],np.float32)
    ortho = np.allclose(view[3,:3], 0)
    if ortho and 'world_to_camera' not in neighbor_pose:
        raise ValueError('orthographic reprojection requires world_to_camera')
    cy, cx = np.nonzero(ids>0)
    sort = np.argsort(ids[cy,cx])
    cy,cx = cy[sort],cx[sort]
    group_ids, offsets, counts = np.unique(ids[cy,cx], return_index=True,return_counts=True)
    for raw_id, offset, count in zip(group_ids, offsets, counts):
        key = str(int(raw_id))
        if raw_id != int(raw_id) or key not in current_pose['world'] or key not in neighbor_pose['world']:
            continue
        iy,ix = cy[offset:offset+count],cx[offset:offset+count]
        obj_motion = np.asarray(neighbor_pose['world'][key]) @ np.linalg.inv(current_pose['world'][key])
        transform = view @ obj_motion
        points = pos[iy,ix]
        clip = np.einsum('ni,ji->nj', points, transform[:,:3].astype(np.float32)) + transform[:,3].astype(np.float32)
        anchor = np.einsum('ni,ji->nj', points, previous[:,:3]) + previous[:,3]
        ok = np.isfinite(clip).all(axis=1) & np.isfinite(anchor).all(axis=1) & (clip[:,3]>1e-6) & (anchor[:,3]>1e-6)
        if ortho:
            depth_row = -(np.asarray(neighbor_pose['world_to_camera']) @ obj_motion)[2]
            depth = np.einsum('ni,i->n', points, depth_row[:3]) + depth_row[3]
            ok &= np.isfinite(depth) & (depth > 0)
        else:
            depth = clip[:,3]
        # Both projections use the same sample hit. Subtracting the integer
        # pixel center here would turn subpixel jitter and DOF into motion.
        delta = clip[ok,:2]/clip[ok,3:4] - anchor[ok,:2]/anchor[ok,3:4]
        dest[iy[ok],ix[ok]] = delta * pixel_scale + origin_delta
        if return_depth:
            pred_z[iy[ok],ix[ok]] = depth[ok]
    return (dest, pred_z) if return_depth else dest


def read_specular_exr(path, *, shot=None):
    """Read a capture as (SpecularFrame, world_position) in top-down order."""
    import OpenEXR
    from phymeo_rendering.specular_temporal import SpecularFrame

    with OpenEXR.File(str(path), separate_channels=True) as image:
        channels = image.channels()

        def vector(name, axes):
            return np.stack([channels[name + '.' + key].pixels for key in axes], axis=-1)

        beauty = vector('Beauty','RGB')
        specular = vector('Specular','RGB')
        position = vector('Position','XYZ')
        normal = vector('Normal','XYZ')
        raw_ids = channels['Object.V'].pixels
        if not np.isfinite(raw_ids).all() or (raw_ids != np.rint(raw_ids)).any():
            raise ValueError('object index pass must contain finite integral IDs')
        ids = raw_ids.astype(np.int32)
        depth = np.where(ids > 0, channels['Depth.V'].pixels, np.inf)
        frame = SpecularFrame(beauty, specular, depth, normal, channels['Roughness.V'].pixels, ids, shot)
    return frame, position
