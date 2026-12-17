"""Read public signal declarations without extracting files or loading native code."""

import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile, is_zipfile


def variables(port):
    """Accept direct file names and ports with a resolved list of scalar names."""
    return (port,) if isinstance(port, str) else port.variable_names


def canonical_unit(unit):
    return {
        "N.m": "N*m",
        "N·m": "N*m",
        "m3/s": "m^3/s",
        "rad/s2": "rad/s^2",
        "rad/s²": "rad/s^2",
        "m/s2": "m/s^2",
        "m/s²": "m/s^2",
    }.get(unit, unit)


def read_manifest(resource, *, references=None):
    """Read the common flattened real-variable layout of FMI 2 and MRDF."""
    path = Path(resource)
    if not path.is_file() or not is_zipfile(path):
        return None
    with ZipFile(path) as archive:
        if "modelDescription.xml" not in archive.namelist():
            return None
        with archive.open("modelDescription.xml") as stream:
            root = ElementTree.parse(stream).getroot()
    # Accept namespaced descriptions. Only direct public variables are relevant.
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    declarations = root.find("ModelVariables")
    if declarations is None:
        raise ValueError(f"{path.name}: missing ModelVariables in modelDescription.xml")
    types = {
        node.get("name"): node[0].get("unit")
        for node in root.findall("TypeDefinitions/*")
        if len(node) and node.get("name")
    }
    metadata = {"inputs": {}, "outputs": {}}
    for item in declarations:
        direction = item.get("causality")
        if direction not in ("input", "output"):
            continue
        if item.tag == "ScalarVariable":
            value = item.find("Real")
            if value is None:
                if references is not None and direction == "input":
                    raise ValueError(f"{path.name}: native MRDF requires Real inputs")
                continue
        elif references is not None:
            raise ValueError(f"{path.name}: expected MRDF ScalarVariable")
        elif item.tag in ("Float32", "Float64"):
            value = item
            if value.find("Dimension") is not None:
                # A native array is not a collection of scalar file variables.
                continue
        else:
            continue
        name = item.get("name")
        table = metadata[direction + "s"]
        if not name or name in table:
            raise ValueError(f"{path.name}: missing or duplicate {direction} name {name!r}")
        table[name] = value.get("unit") or types.get(value.get("declaredType"))
        if references is not None:
            raw = item.get("valueReference", "")
            if not raw.isdecimal() or int(raw) > 0xFFFFFFFF:
                raise ValueError(f"{path.name}: invalid valueReference for {name}")
            references[direction + "s"][name] = int(raw)
    return metadata


_INDEX = re.compile(r"(.+?)(?:\[(\d+)\]|(\d+))\Z")


class VariableTable:
    """Index a single file direction once. Keep file names, including their numbering."""

    def __init__(self, variables, direction):
        if not isinstance(variables, Mapping):
            raise TypeError(f"{direction} metadata must map variable names to units")
        self.direction = direction
        self.units = {}
        self.groups = {}
        for name, unit in variables.items():
            if (
                not isinstance(name, str)
                or not name
                or (unit is not None and not isinstance(unit, str))
            ):
                raise TypeError(f"{direction} metadata requires a variable name and a unit or None")
            self.units[name] = canonical_unit(unit or None)
            match = _INDEX.fullmatch(name)
            if match:
                base, index, suffix = match.groups()
                self.groups.setdefault(base, {}).setdefault(bool(index), []).append(
                    (int(index or suffix), name)
                )

    def resolve(self, variable, unit, shape):
        """Explicit shape can disambiguate a scalar from an indexed group."""
        scalar = variable in self.units
        groups = self.groups.get(variable, {})
        if scalar and groups and shape is None:
            raise ValueError(f"{variable}: both scalar and indexed variables exist, specify shape")
        if scalar and (not groups or shape == ()):
            names, found = (variable,), ()
        elif groups:
            if len(groups) != 1:
                raise ValueError(f"{variable}: ambiguous indexed names, bind individual variables")
            numbered = sorted(next(iter(groups.values())))
            if any(index != i for i, (index, _) in enumerate(numbered, start=1)):
                raise ValueError(f"{variable}: expected contiguous indices starting at 1")
            names = tuple(name for _, name in numbered)
            found = (len(names),)
        else:
            raise ValueError(f"missing {self.direction} variable {variable!r} in metadata")
        if shape is not None and shape != found:
            raise ValueError(
                f"{variable}: explicit shape {shape} conflicts with file shape {found}"
            )
        reported = {self.units[name] for name in names} - {None}
        if len(reported) > 1:
            raise ValueError(
                f"{variable}: mixed file units {sorted(reported)}, bind channels separately"
            )
        file_unit = next(iter(reported), None)
        if unit and file_unit and canonical_unit(unit) != file_unit:
            warnings.warn(
                f"{variable}: using explicit unit {unit!r} over file unit {file_unit!r}",
                UserWarning,
                stacklevel=4,
            )
        return unit or file_unit, found, names
