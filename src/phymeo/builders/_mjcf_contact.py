"""Lower named MJCF contact pairs into the compiled geometry index space."""

from ._robot_xml import _attributes, _children, _numbers

_PAIR_DEFAULTS = {
    "friction": (1., 1., .005, .0001, .0001),
    "solref": (.02, 1.),
    "solreffriction": (0., 0.),
    "solimp": (.9, .95, .001, .5, 2.),
}


def apply_defaults(tag, defaults, values):
    merged = {**defaults, **values}
    if tag in {"pair", "joint"}:
        fields = _PAIR_DEFAULTS.keys() if tag == "pair" else {
            "solreflimit", "solimplimit", "solreffriction", "solimpfriction",
        }
        for field in fields & defaults.keys() & values.keys():
            # MJCF patches a vector prefix, retaining the class's remaining values.
            prefix = values[field].split()
            if prefix:
                merged[field] = " ".join(prefix + defaults[field].split()[len(prefix):])
    return merged


def bind_mjcf_contacts(template, assets, sources):
    overrides, pairs = {}, []
    for asset, (_, root) in zip(assets, sources, strict=True):
        if root.tag != "mujoco":
            continue
        names = set()
        prefix = asset.name + "::"
        for block in root.findall("contact"):
            _attributes(block, set(), "MJCF contact")
            _children(block, {"pair"}, "MJCF contact")
            for pair in block:
                _attributes(pair, {"name", "geom1", "geom2", "condim", "gap", "margin", *_PAIR_DEFAULTS}, "MJCF pair")
                _children(pair, set(), "MJCF pair")
                first, second = (pair.get(key) for key in ("geom1", "geom2"))
                if not first or not second or first == second:
                    raise ValueError("MJCF pair requires two distinct geometry names")
                key = tuple(sorted((first, second)))
                if key in names:
                    raise ValueError(f"duplicate MJCF contact pair {key}")
                names.add(key)
                dim = int(pair.get("condim", "3"))
                if dim not in (1, 3, 4, 6):
                    raise ValueError("MJCF pair condim must be 1, 3, 4 or 6")
                fields = {"condim": dim}
                for k, defaults in _PAIR_DEFAULTS.items():
                    width = len(pair.attrib[k].split()) if k in pair.attrib else 0
                    if width > len(defaults) or (k in pair.attrib and not width):
                        raise ValueError(f"invalid MJCF pair {k} width")
                    fields[k] = (tuple(_numbers(pair, k, width, "MJCF pair")) if width else ()) + defaults[width:]
                for k in ("gap", "margin"):
                    fields[k] = float(_numbers(pair, k, 1, "MJCF pair", (0.,))[0])
                pairs.append((prefix + first, prefix + second, fields))
        # Zero-mask geoms normally contribute only display/inertia. Explicit
        # pair participants remain colliders but are excluded from automatic pairs.
        participants = {name for key in names for name in key}
        for geom in root.findall("worldbody//geom"):
            masks = {k: int(geom.get(k, "1")) for k in ("contype", "conaffinity")}
            if all(v == 1 for v in masks.values()):
                continue
            if any(masks.values()) or geom.get("name") in participants:
                overrides[prefix + geom.attrib["name"]] = masks
    return template.bind(1).with_geom_contacts(overrides, pairs).template if pairs or overrides else template
