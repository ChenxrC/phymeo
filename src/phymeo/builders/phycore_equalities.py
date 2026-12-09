"""Cold input rows shared by Stage and the autonomous MJCF reader."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NativeJointEquality:
    name: str
    joint1: str
    joint2: str | None
    polynomial: tuple = (0., 1., 0., 0., 0.)
    enabled: bool = True
    solref: tuple | None = None
    solimp: tuple | None = None

    def bind(self, joint_indices):
        if (self.joint1 not in joint_indices or self.joint1 == self.joint2
                or self.joint2 is not None and self.joint2 not in joint_indices):
            raise ValueError(f"{self.name}: expected distinct scalar joint references")
        if type(self.enabled) is not bool:
            raise ValueError(f"{self.name}: equality enabled must be boolean")
        for field, values, width in (("polynomial", self.polynomial, 5),
                                     ("solref", self.solref, 2), ("solimp", self.solimp, 5)):
            if values is None and field != "polynomial":
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                row = np.asarray(values, dtype=np.float32)
            if row.shape != (width,) or not np.isfinite(row).all():
                raise ValueError(f"{self.name}: {field} requires {width} finite float32 values")
        return (joint_indices[self.joint1], joint_indices.get(self.joint2, -1),
                self.polynomial, self.enabled, self.solref, self.solimp)


@dataclass(frozen=True)
class NativeSiteEquality:
    name: str
    kind: str
    site1: str
    site2: str
    enabled: bool
    torque_scale: float
    solref: tuple | None
    solimp: tuple | None

    def bind(self, indices):
        first, second = indices[self.site1], indices[self.site2]
        data = (0.,) * 10 + (self.torque_scale,)
        return first, second, data, self.enabled, True, self.solref, self.solimp


@dataclass(frozen=True)
class ImportedEqualities:
    joints: tuple = ()
    welds: tuple = ()
    connects: tuple = ()
    sites: tuple = ()
    descriptors: tuple = ()
    tendons: tuple = ()

    @classmethod
    def combine(cls, inputs):
        groups = tuple(inputs)
        return cls(*(tuple(row for group in groups for row in getattr(group, field))
                     for field in ("joints", "welds", "connects", "sites", "descriptors", "tendons")))


def bind_kinematic_equalities(body_rows, joints, sites, joint_ids, site_ids, *, extra_names=()):
    """Use the same native type ordering for scalar and quaternion joint trees."""
    rows = dict(body_rows)
    for kind in ("connect", "weld"):
        selected = tuple(site for site in sites if site.kind == kind)
        rows[f"{kind}_names"] += tuple(site.name for site in selected)
        rows[f"{kind}_rows"] += tuple(site.bind(site_ids) for site in selected)
    names = tuple(row.name for row in joints)
    all_names = (*names, *rows["weld_names"], *rows["connect_names"], *extra_names)
    if len(set(all_names)) != len(all_names):
        raise ValueError("PhyCore equality names must be unique across Stage and MJCF assets")
    return dict(**rows, joint_equalities=tuple(row.bind(joint_ids) for row in joints),
                joint_equality_names=names)
