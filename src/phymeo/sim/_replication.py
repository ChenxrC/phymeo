"""Copy authored world declarations without compiling a model or rereading its assets."""

from copy import deepcopy
from dataclasses import replace

from ..actuation.transmissions.point_to_point import PointToPoint, Tendon
from ._model import _integer
from ._particles import ParticleHandle


def _scene_settings(target, template, existing_count, count):
    from ..builders.phycore_gravity import compile_world_gravity
    from ..core.scene import fingerprint

    if template._multibody_settings is None and target._multibody_settings is None:
        return None
    settings = dict(target._multibody_settings or {})
    incoming = dict(template._multibody_settings or {})
    previous = compile_world_gravity(settings.pop("world_gravity", None))
    gravity = compile_world_gravity(incoming.pop("world_gravity", None))
    if len(gravity) > 1:
        raise ValueError("single-world template needs at most one world gravity row")
    if previous or gravity:
        if previous and len(previous) != existing_count:
            raise ValueError("destination world gravity rows must match its existing worlds")
        settings["world_gravity"] = ((previous or (target.gravity,) * existing_count)
                                     + (gravity or (template.gravity,)) * count)
    for name, value in incoming.items():
        if name in settings and fingerprint(settings[name]) != fingerprint(value):
            raise ValueError(f"conflicting scene-wide multibody setting: {name}")
        settings[name] = deepcopy(value)
    return settings


def _copy_drives(target, staged, template, handles, world):
    """Rebind the template's ports to the new world before publishing any handles."""
    sites = {}
    for source in template._sites:
        body = source.body
        if body is not None:
            body = replace(body, asset=handles[body.asset])
        site = replace(source, builder_id=staged._identity, world=world, body=body,
                       index=len(target._sites) + len(staged._sites))
        sites[source] = site
        staged._sites.append(site)

    def remap(binding):
        if isinstance(binding, PointToPoint):
            return replace(binding, start=sites[binding.start], end=sites[binding.end])
        if isinstance(binding, Tendon):
            return replace(binding, sites=tuple(sites[s] for s in binding.sites))
        joints = tuple(replace(j, asset=handles[j.asset]) for j in binding.joints)
        return replace(binding, joints=joints)

    for actuator in template._actuators:
        if actuator.transmissions is None:
            definition = replace(actuator, transmission=remap(actuator.transmission))
        else:
            definition = replace(actuator, transmissions={
                name: remap(binding) for name, binding in actuator.transmissions.items()
            })
        staged.add_actuator(definition, name=actuator.name)


def replicate(target, template, count):
    from ._builder import ModelBuilder

    if not isinstance(template, ModelBuilder) or target is template:
        raise ValueError("replicate requires a separate single-world ModelBuilder")
    count = _integer(count, "copy_count")
    if count == 0:
        raise ValueError("copy_count must be positive")
    # Cross-builder copies can be requested in either direction.
    first, second = sorted((target, template), key=id)
    with first._lock, second._lock:
        if len(template.world_keys) != 1:
            raise ValueError("replicate requires a single-world template")
        if template.gravity != target.gravity and not template._particles:
            raise ValueError("asset template and destination must have the same gravity")
        placeholder = (target._implicit_world and len(target.world_keys) == 1
                       and not target._names[target.world_key] and not target._particles and not target._sites
                       and not target._ground_heights and not target._contact_materials
                       and not target._ground_handles)
        start = target.world_key if placeholder else max(target.world_keys) + 1
        keys = tuple(range(start, start + count))
        # Build the entire addition off to the side. Published handles belong to the destination.
        staged = ModelBuilder(world_keys=keys, gravity=target.gravity)
        staged._identity = target._identity
        source = template.world_key
        template_height = template._declared_ground_height(source)
        authored = sorted((*template._rows, *template._body_drafts, *template._multibody_imports),
                          key=lambda handle: handle.index)
        rigid_pairs, coupled_pairs = [], []
        settings = _scene_settings(target, template, 0 if placeholder else len(target.world_keys), count)
        for world in keys:
            handles = {}
            for old in authored:
                new = staged._new_handle(world, old.name, old.name)
                handles[old] = new
                staged._names[world].add(new.name)
                if old in template._rows:
                    placed = template._rows[old]
                    row = replace(placed.row, handle=new, base_orientation=placed.authored_orientation)
                    staged._rows[new] = replace(placed, row=row)
                elif old in template._body_drafts:
                    staged._body_drafts[new] = replace(template._body_drafts[old], handle=new)
                else:
                    staged._multibody_imports[new] = template._multibody_imports[old]
            _copy_drives(target, staged, template, handles, world)
            for pair in template._pairs:
                rigid_pairs.append(replace(pair, first=replace(pair.first, asset=handles[pair.first.asset]),
                                           second=replace(pair.second, asset=handles[pair.second.asset])))
            coupled_pairs.extend(replace(pair, first=handles[pair.first], second=handles[pair.second])
                                 for pair in template._coupled_pairs)
            if source in template._terrain:
                staged._terrain[world] = handles[template._terrain[source]]
            staged._world_gravity[world] = template._world_gravity[source]
            staged._ground_enabled[world] = template._ground_enabled[source] or target._default_ground
            if template._ground_enabled[source] or template_height is not None:
                material = template._world_ground_materials.get(source, template._ground_material)
                if material is not None:
                    staged._world_ground_materials[world] = material
            if template_height is not None:
                staged._ground_heights[world] = template_height
            if source in template._contact_materials:
                staged._contact_materials[world] = template._contact_materials[source]
            offset = len(target._particles) + len(staged._particles)
            for particle, data in template._particles.items():
                staged._particles[ParticleHandle(offset + particle.index, world)] = data
            staged._elastic_meshes.extend(m.shifted(world, offset) for m in template._elastic_meshes)
            staged._mpm_parameters.update((offset + index, material)
                                          for index, material in template._mpm_parameters.items())
            staged._distance_constraints.extend((offset + i, offset + j, rest, compliance)
                                                for i, j, rest, compliance in template._distance_constraints)

        target._world_keys = keys if placeholder else (*target.world_keys, *keys)
        target._implicit_world = False
        target._multibody_settings = settings
        target._rows.update(staged._rows)
        target._body_drafts.update(staged._body_drafts)
        target._multibody_imports.update(staged._multibody_imports)
        target._actuators.extend(staged._actuators)
        target._sites.extend(staged._sites)
        target._names.update(staged._names)
        target._terrain.update(staged._terrain)
        target._world_gravity.update(staged._world_gravity)
        target._ground_enabled.update(staged._ground_enabled)
        target._world_ground_materials.update(staged._world_ground_materials)
        target._ground_heights.update(staged._ground_heights)
        target._contact_materials.update(staged._contact_materials)
        target._pairs += tuple(rigid_pairs)
        target._coupled_pairs += tuple(coupled_pairs)
        target._particles.update(staged._particles)
        target._elastic_meshes.extend(staged._elastic_meshes)
        target._mpm_parameters.update(staged._mpm_parameters)
        target._distance_constraints.extend(staged._distance_constraints)
        return keys
