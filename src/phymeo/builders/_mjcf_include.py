"""Assemble local MJCF fragments before building catalogs and solver models."""

import os
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET


def expand_includes(root, path):
    """Splice fragment children in order and return the exact input dependency hashes."""
    if root.find(".//include") is None:
        return ()
    main = Path(path).resolve()
    seen = {main}
    dependencies = []
    mesh_owners = {}

    def expand(parent, owner):
        children = []
        for node in parent:
            if node.tag != "include":
                if node.tag in {"mesh", "hfield"} and "file" in node.attrib:
                    mesh_owners[node] = owner.parent
                expand(node, owner)
                children.append(node)
                continue
            filename = node.get("file", "").strip()
            if not filename or set(node.attrib) != {"file"} or len(node):
                raise ValueError(f"{owner}: expected <include file='...'> without children")
            rel = Path(filename.replace("\\", "/"))
            target = main.parent / rel
            if not target.is_file():
                target = owner.parent / rel
            target = target.resolve()
            if target in seen:
                raise ValueError(f"{owner}: repeated or cyclic MJCF include {target}")
            seen.add(target)
            try:
                content = target.read_bytes()
                fragment = ET.fromstring(content)
            except (OSError, ET.ParseError) as exc:
                raise ValueError(f"{owner}: cannot load MJCF include {filename!r} ({target}): {exc}") from exc
            if not len(fragment):
                raise ValueError(f"{target}: MJCF include has no child elements")
            dependencies.append((target.as_posix(), sha256(content).hexdigest()))
            expand(fragment, target)
            children.extend(fragment)
        parent[:] = children

    expand(root, main)
    # A top-level fragment can contribute a second worldbody/actuator/etc.
    # PHYMEO's readers expect one container per category, in declaration order.
    for tag in ("worldbody", "asset", "actuator", "tendon", "equality", "contact", "sensor", "keyframe"):
        blocks = root.findall(tag)
        if len(blocks) > 1 and all(not block.attrib for block in blocks):
            for extra in blocks[1:]:
                blocks[0].extend(extra)
                root.remove(extra)
    # MuJoCo searches the main mesh directory first, then the declaring XML's
    # directory. Freeze this choice before downstream parsers lose that context.
    compiler = root.find("compiler")
    options = {} if compiler is None else compiler.attrib
    directory = main.parent / options.get("meshdir", options.get("assetdir", ""))
    strip = options.get("strippath") == "true"
    resolved = {}
    rebase = False
    for mesh in (*root.findall("asset/mesh[@file]"), *root.findall("asset/hfield[@file]")):
        file = Path(mesh.get("file").replace("\\", "/"))
        if strip:
            file = Path(file.name)
        primary = directory / file
        alternate = mesh_owners[mesh] / file
        if not primary.is_file() and alternate.is_file():
            primary = alternate
            rebase = True
        resolved[mesh] = primary
    if rebase:
        for mesh, location in resolved.items():
            try:
                relative = os.path.relpath(location, main.parent)
            except ValueError:  # Absolute paths on different Windows drives.
                relative = str(location)
            mesh.set("file", Path(relative).as_posix())
        if compiler is not None:
            compiler.set("meshdir", ".")
            if strip:
                compiler.set("strippath", "false")
    return tuple(dependencies)
