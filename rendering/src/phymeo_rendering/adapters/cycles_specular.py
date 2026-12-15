"""Cycles adapter for filtering normal-mapped Principled reflection lobes.

The nodes estimate primary-ray pixel differentials from the camera projection and
local tangent plane. Sixteen deterministic taps integrate unit tangent normals
over this footprint. As in the native moment path, unresolved variance scales
the GGX alpha-squared parameter. This scalar lobe approximation cannot reproduce
an arbitrary anisotropic normal distribution. At very large footprints the
bounded quadrature is an approximation, not a substitute for an EWA mip sampler.
"""
from dataclasses import dataclass

_TAG = "phymeo_specular_aa_v1"
# A centered Latin hypercube. Both screen axes have 16 different sample strata.
_TAPS = tuple(((i + .5) / 16 - .5, (j + .5) / 16 - .5)
              for i, j in enumerate((1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14)))


def _source(socket):
    return socket.links[0].from_socket if socket.is_linked else None


def _set(tree, socket, value):
    if hasattr(value, "is_output"):
        tree.links.new(value, socket)
    else:
        socket.default_value = value


class _Nodes:
    """Construct node expressions without losing scalar/vector socket types."""
    def __init__(self, tree):
        self.tree = tree

    def node(self, name):
        return self.tree.nodes.new(name)

    def math(self, op, a, b=None):
        n = self.node("ShaderNodeMath")
        n.operation = op
        _set(self.tree, n.inputs[0], a)
        if b is not None:
            _set(self.tree, n.inputs[1], b)
        return n.outputs[0]

    def vec(self, op, a, b=None):
        n = self.node("ShaderNodeVectorMath")
        n.operation = op
        _set(self.tree, n.inputs[0], a)
        if b is not None:
            _set(self.tree, n.inputs["Scale"] if op == "SCALE" else n.inputs[1], b)
        return n.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT") else "Vector"]

    def transform(self, value, src, dest, kind):
        n = self.node("ShaderNodeVectorTransform")
        n.convert_from, n.convert_to, n.vector_type = src, dest, kind
        _set(self.tree, n.inputs[0], value)
        return n.outputs[0]

    def constant(self, name, val):
        n = self.node("ShaderNodeValue")
        n.name = name
        n.outputs[0].default_value = val
        return n.outputs[0]


def _mapped_object_source(texture):
    out = _source(texture.inputs["Vector"])
    mapping = None
    if out is not None and out.node.type == "MAPPING":
        mapping = out.node
        if mapping.vector_type not in ("POINT", "VECTOR") or any(
                mapping.inputs[k].is_linked for k in ("Scale", "Rotation")):
            raise ValueError("Pass coordinate_differentials for a nonlinear or driven Mapping node")
        out = _source(mapping.inputs["Vector"])
    if (out is None or out.node.type != "TEX_COORD" or out.name != "Object"
            or out.node.object is not None or out.node.from_instancer):
        raise ValueError("Default pixel footprint requires the shaded object's Object coordinates; "
                         "supply coordinate_differentials=(dx, dy) for UV or custom mappings")
    return mapping


def _camera_pitch(scene):
    camera = scene.camera
    if camera is None or camera.data.type not in ("PERSP", "ORTHO"):
        raise ValueError("Camera pixel footprints require a perspective or orthographic camera")
    r = scene.render
    width = max(1, r.resolution_x * r.resolution_percentage // 100)
    height = max(1, r.resolution_y * r.resolution_percentage // 100)
    persp = camera.data.type == "PERSP"
    frame = camera.data.view_frame(scene=scene)
    xs = [v.x / abs(v.z) if persp else v.x for v in frame]
    ys = [v.y / abs(v.z) if persp else v.y for v in frame]
    return (max(xs) - min(xs)) / width, (max(ys) - min(ys)) / height, float(persp)


def _camera_gradients(g, mapping):
    geom = g.node("ShaderNodeNewGeometry")
    p = g.transform(geom.outputs["Position"], "WORLD", "CAMERA", "POINT")
    persp = g.constant("Perspective", 1.)
    inv = g.math("SUBTRACT", 1., persp)
    ray = g.vec("ADD", g.vec("SCALE", p, persp), g.vec("SCALE", (0, 0, -1), inv))
    ray = g.vec("NORMALIZE", g.transform(ray, "CAMERA", "WORLD", "VECTOR"))
    depth = g.node("ShaderNodeCameraData").outputs["View Z Depth"]
    factor = g.math("ADD", g.math("MULTIPLY", depth, persp), inv)
    # Bound the signed denominator at grazing angles.
    normal = geom.outputs["True Normal"]
    dot = g.vec("DOT_PRODUCT", normal, ray)
    denom = g.math("MULTIPLY", g.math("SIGN", dot),
                   g.math("MAXIMUM", g.math("ABSOLUTE", dot), 1e-4))
    gradients = []
    for name, axis in (("Pixel X", (1,0,0)), ("Pixel Y", (0,1,0))):
        axis = g.vec("NORMALIZE", g.transform(axis, "CAMERA", "WORLD", "VECTOR"))
        correction = g.math("DIVIDE", g.vec("DOT_PRODUCT", normal, axis), denom)
        tangent = g.vec("SUBTRACT", axis, g.vec("SCALE", ray, correction))
        pitch = g.math("MULTIPLY", g.constant(name, 0.), factor)
        obj = g.transform(g.vec("SCALE", tangent, pitch), "WORLD", "OBJECT", "VECTOR")
        if mapping is not None:
            m = g.node("ShaderNodeMapping")
            m.vector_type = "VECTOR"
            for key in ("Scale", "Rotation"):
                default = mapping.inputs[key].default_value
                m.inputs[key].default_value = tuple(default)
            _set(g.tree, m.inputs["Vector"], obj)
            obj = m.outputs[0]
        gradients.append(obj)
    return gradients


def _image(g, texture, uv):
    n = g.node("ShaderNodeTexImage")
    n.image = texture.image
    for key in ("projection", "projection_blend", "extension", "interpolation"):
        setattr(n, key, getattr(texture, key))
    _set(g.tree, n.inputs["Vector"], uv)
    # Source image is declared Non-Color, just like the authored Normal Map node.
    rgb = g.vec("SUBTRACT", g.vec("SCALE", n.outputs["Color"], 2.), (1,1,1))
    return g.vec("NORMALIZE", rgb)


def _build_group(texture, nmap, mapping, external):
    import bpy
    tree = bpy.data.node_groups.new("Phymeo | Specular footprint", "ShaderNodeTree")
    for name, kind in (("Coordinates", "Vector"), ("Authored Color", "Color"), ("Strength", "Float"),
                       ("Roughness", "Float"), ("Pixel dx", "Vector"), ("Pixel dy", "Vector")):
        tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + kind)
    for name, kind in (("Normal","Vector"), ("Roughness","Float")):
        tree.interface.new_socket(name=name, in_out="OUTPUT", socket_type="NodeSocket" + kind)
    g = _Nodes(tree)
    params = g.node("NodeGroupInput").outputs
    output = g.node("NodeGroupOutput")
    if external:
        dx, dy = params["Pixel dx"], params["Pixel dy"]
    else:
        dx, dy = _camera_gradients(g, mapping)
    width, height = texture.image.size
    scale = (width, height, 0) if texture.projection == "FLAT" else (max(width,height),)*3
    major = g.math("MAXIMUM", *(g.vec("LENGTH",g.vec("MULTIPLY",v,scale)) for v in (dx,dy)))
    # Retract samples to the pixel centre for resolved detail. Over one texel,
    # integrate only the excess support, accounting for existing texel filtering.
    fraction = g.math("MAXIMUM", 0., g.math("SUBTRACT", 1., g.math("DIVIDE", 1., major)))
    # Cycles safe divide by zero is zero; force a zero footprint to stay resolved.
    fraction = g.math("MULTIPLY", fraction, g.math("GREATER_THAN", major, 1.))
    dx, dy = (g.vec("SCALE", v, fraction) for v in (dx, dy))
    taps = []
    for fx, fy in _TAPS:
        offset = g.vec("ADD", g.vec("SCALE", dx, fx), g.vec("SCALE", dy, fy))
        taps.append(_image(g, texture, g.vec("ADD", params["Coordinates"], offset)))
    while len(taps) > 1:
        taps = [g.vec("ADD", a, b) for a,b in zip(taps[::2], taps[1::2])]
    mean = g.vec("SCALE", taps[0], 1 / len(_TAPS))
    length2 = g.vec("DOT_PRODUCT", mean, mean)
    # Native semantic: E[|n|²] = 1 for unit normal taps. Remove the small
    # floating-point floor so constant maps don't roughen mirror surfaces.
    variance = g.math("MAXIMUM", 0., g.math("SUBTRACT", 1.-5e-7, length2))
    variance = g.math("DIVIDE", variance, g.math("MAXIMUM", length2, 1e-4))
    variance = g.math("MULTIPLY", variance, g.math("POWER", params["Strength"], 2.))
    r4 = g.math("POWER", params["Roughness"], 4.)
    rough = g.math("POWER", g.math("MINIMUM", 1., g.math("ADD", r4, variance)), .25)
    n = g.node("ShaderNodeNormalMap")
    n.space, n.uv_map = nmap.space, nmap.uv_map
    _set(tree, n.inputs["Strength"], params["Strength"])
    encoded = g.vec("ADD", g.vec("SCALE", g.vec("NORMALIZE", mean), .5), (.5,.5,.5))
    # Blender allows painted normal vectors of non-unit length. Preserve its
    # exact authored strength response at magnification, even for such inputs.
    mix = g.node("ShaderNodeMixRGB")
    _set(tree, mix.inputs[0], g.math("MINIMUM", 1., g.math("MAXIMUM", 0.,
                        g.math("SUBTRACT", major, 1.))))
    _set(tree, mix.inputs[1], params["Authored Color"])
    _set(tree, mix.inputs[2], encoded)
    _set(tree, n.inputs["Color"], mix.outputs[0])
    _set(tree, output.inputs["Normal"], n.outputs["Normal"])
    _set(tree, output.inputs["Roughness"], rough)
    return tree


@dataclass
class SpecularAntialiasing:
    """Installed lobe groups; update after lens, projection or resolution changes."""
    groups: tuple

    def update_camera(self, scene):
        pitch = None
        for group in self.groups:
            nodes = group.node_tree.nodes
            if "Pixel X" in nodes:
                if pitch is None:
                    pitch = _camera_pitch(scene)
                for name, value in zip(("Pixel X", "Pixel Y", "Perspective"), pitch):
                    socket = nodes[name].outputs[0]
                    if socket.default_value != value:
                        socket.default_value = value


def install_specular_antialiasing(material, *, scene, bsdf=None, coordinate_differentials=None):
    """Opt in linked base/coat tangent normal maps on a Principled BSDF.

    By default, follow an Image Texture fed by Object coordinates, optionally
    through a static affine Point/Vector Mapping. FLAT/BOX projections supported.
    Custom UV mappings can supply (dcoord/dpixel_x, dcoord/dpixel_y) output
    sockets in the Image Texture's own coordinate system. The camera estimate is
    for primary rays; ray differentials through additional bounces are unavailable.
    Unmapped coats keep their geometric normal and their authored roughness.
    """
    if not material.use_nodes:
        raise ValueError("Material must use a Principled node tree")
    tree = material.node_tree
    if bsdf is None:
        bsdfs = [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]
        if len(bsdfs) != 1:
            raise ValueError("Select the desired Principled BSDF with bsdf=")
        bsdf = bsdfs[0]
    if bsdf.type != "BSDF_PRINCIPLED" or bsdf.id_data != tree:
        raise ValueError("bsdf must belong to the supplied material")
    if coordinate_differentials is not None:
        if len(coordinate_differentials) != 2 or any(
                not sock.is_output or sock.type != "VECTOR" or sock.id_data != tree
                for sock in coordinate_differentials):
            raise ValueError("coordinate_differentials must be two vector output sockets of this material")
    groups, pending = [], []
    for normal_key, rough_key in (("Normal","Roughness"), ("Coat Normal","Coat Roughness")):
        out = _source(bsdf.inputs[normal_key])
        if out is None:
            continue
        normal = out.node
        if normal.get(_TAG):
            groups.append(normal)
            continue
        if normal.type != "NORMAL_MAP" or normal.space != "TANGENT":
            raise ValueError(f"{normal_key} requires a tangent-space Normal Map node")
        src = _source(normal.inputs["Color"])
        if src is None or src.node.type != "TEX_IMAGE" or src.name != "Color":
            raise ValueError("Normal Map color must be driven by an Image Texture")
        tex = src.node
        if tex.image is None or min(tex.image.size) < 1 or not tex.image.colorspace_settings.is_data:
            raise ValueError("Normal map requires a loaded, non-color image")
        if tex.image.source not in ("FILE","GENERATED") or tex.projection not in ("BOX","FLAT"):
            raise ValueError("Supports flat or box-projected ordinary 2D normal textures")
        mapping = None
        if coordinate_differentials is None:
            _camera_pitch(scene)
            mapping = _mapped_object_source(tex)
        pending.append((normal_key,rough_key,normal,tex,mapping))
    if not pending and not groups:
        raise ValueError("No image normal map is connected to this Principled shader")
    for normal_key,rough_key,normal,tex,mapping in pending:
        group_tree = _build_group(tex,normal,mapping,coordinate_differentials is not None)
        group = tree.nodes.new("ShaderNodeGroup")
        group.node_tree = group_tree
        group.label = f"Specular AA · {normal_key}"
        group.location = (bsdf.location.x-260, normal.location.y)
        group[_TAG] = True
        uv = _source(tex.inputs["Vector"])
        if uv is None:
            uv = tree.nodes.new("ShaderNodeUVMap").outputs[0]
        _set(tree, group.inputs["Coordinates"], uv)
        _set(tree, group.inputs["Authored Color"], tex.outputs["Color"])
        if coordinate_differentials is not None:
            for key, sock in zip(("Pixel dx", "Pixel dy"), coordinate_differentials):
                _set(tree, group.inputs[key], sock)
        for key, target in ((rough_key,"Roughness"),("Strength","Strength")):
            source = normal.inputs[key] if key == "Strength" else bsdf.inputs[key]
            _set(tree, group.inputs[target], _source(source) or source.default_value)
        _set(tree, bsdf.inputs[normal_key], group.outputs["Normal"])
        _set(tree, bsdf.inputs[rough_key], group.outputs["Roughness"])
        groups.append(group)
    result = SpecularAntialiasing(tuple(groups))
    result.update_camera(scene)
    return result
