"""Port inference is static and independent of installed native libraries."""

from dataclasses import replace
from math import pi
from pathlib import Path
from zipfile import ZipFile

import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.actuation.models.descriptor import variables


def resource(tmp_path, names, *, suffix="mrdf", namespace=""):
    root = "ModelDescription" if suffix == "mrdf" else "fmiModelDescription"
    rows = []
    for direction, name, unit in names:
        attribute = "" if unit is None else f'unit="{unit}"'
        if unit == "SpeedType":
            attribute = 'declaredType="SpeedType"'
        rows.append(
            f'<ScalarVariable name="{name}" causality="{direction}"><Real {attribute}/></ScalarVariable>'
        )
    path = tmp_path / f"model.{suffix}"
    with ZipFile(path, "w") as z:
        z.writestr(
            "modelDescription.xml",
            (
                f'<{root} {namespace}><TypeDefinitions><SimpleType name="SpeedType">'
                '<Real unit="rpm"/></SimpleType></TypeDefinitions>'
                f"<ModelVariables>{''.join(rows)}</ModelVariables></{root}>"
            ),
        )
    return str(path)


def arm():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    return b, b.lookup(robot, "joint", "yaw")


class Measurements(ac.Encoder):
    def signals(self, state):
        return {"flange_speed": tuple(2 * pi * i for i in range(1, 7))}


class ShaftFile(ac.FileAdapter):
    def validate(self, resource, descriptor):
        assert descriptor.inputs["flange_speed"].shape == (6,)
        assert descriptor.inputs["flange_speed"].unit == "rpm"

    def evaluate(self, resource, inputs, memory, dt):
        assert tuple(inputs) == tuple(f"flangeSpeed{i}" for i in range(1, 7))
        assert tuple(inputs.values()) == pytest.approx(tuple(60 * i for i in range(1, 7)))
        return ac.ExternalResult({"T": 1.5, **{f"I[{i}]": 100 * i for i in range(1, 11)}})


@pytest.mark.parametrize("suffix", ["mrdf", "fmu"])
def test_infer_numeric_suffix_declared_type_and_bracket_order(tmp_path, suffix):
    path = resource(
        tmp_path,
        [
            *(("input", f"flangeSpeed{i}", "SpeedType") for i in (2, 3, 5, 4, 6, 1)),
            *(("output", f"I[{i}]", "mA") for i in range(10, 0, -1)),
            ("output", "T", "N.m"),
        ],
        suffix=suffix,
        namespace='xmlns="urn:test"',
    )
    backend = (ac.MRDF if suffix == "mrdf" else ac.FMI)(path, adapter=ShaftFile())
    model = ac.ExternalModel(
        backend=backend,
        type_id="test.shaft",
        mechanical_port=ac.RotationalPort(),
        inputs={"flange_speed": ac.InputPort("flangeSpeed", source="sensor.flange_speed")},
        outputs={"torque": ac.OutputPort("T"), "current": ac.OutputPort("I")},
    )
    assert model.descriptor.outputs["current"].shape == (10,)
    assert model.descriptor.outputs["torque"].unit == "N*m"
    b, joint = arm()
    h = b.add_actuator(joint=joint, model=model, sensor=Measurements())
    m = b.finalize()
    a, out, control = m.state(), m.state(), m.control()
    h.step(a, out, control, dt=0.001)
    assert out.actuator(h).outputs["current"] == pytest.approx([i / 10 for i in range(1, 11)])
    assert out.actuator(h).effort == 1.5


def test_file_controller_infers_unitless_groups_and_expands_defaults(tmp_path):
    path = resource(
        tmp_path,
        [
            *(("input", f"axes[{i}]", None) for i in range(1, 9)),
            ("input", "bus", None),
            *(("output", f"d[{i}]", None) for i in range(1, 11)),
        ],
    )
    c = ac.ExternalController(
        backend=ac.MRDF(path),
        inputs={
            "axes": ac.InputPort("axes", source="sensor.axes"),
            "bus_voltage": ac.InputPort("bus", source="model.bus_voltage"),
        },
        outputs={"duty": ac.OutputPort("d")},
    )
    assert c.inputs["axes"].shape == (8,)
    assert c.inputs["axes"].default == (0.0,) * 8
    assert c.inputs["bus_voltage"].unit == "V"
    assert c.outputs["duty"].shape == (10,)
    assert c.outputs["duty"].unit == "1"


def test_descriptor_template_retains_omitted_fields_until_file_binding(tmp_path):
    template = ac.ModelDescriptor(
        type_id="tests.registry",
        mechanical_port=ac.RotationalPort(),
        inputs={"voltage": ac.InputPort("volts")},
        outputs={"torque": ac.Signal.EFFORT},
    )
    registry = ac.ModelRegistry()
    registry.register(template)
    path = resource(
        tmp_path,
        [
            ("input", "volts[1]", "mV"),
            ("input", "volts[2]", "mV"),
            ("output", "torque", None),
        ],
    )
    spec = registry.create("tests.registry", backend=ac.FMI(path))
    assert spec.descriptor.inputs["voltage"].unit == "mV"
    assert spec.descriptor.inputs["voltage"].shape == (2,)
    assert spec.descriptor.outputs["torque"].unit == "N*m"
    assert template.inputs["voltage"].unit == "V"
    assert template.inputs["voltage"].shape == ()


def test_override_bad_file_unit_without_accepting_incompatible_physics(tmp_path):
    backend = ac.MRDF(resource(tmp_path, [("input", "w", "rad"), ("output", "T", None)]))

    def motor(unit):
        return ac.ExternalModel(
            type_id="tests.bad_unit",
            backend=backend,
            mechanical_port=ac.RotationalPort(),
            inputs={"velocity": ac.InputPort("w", unit=unit)},
            outputs={"torque": ac.OutputPort("T")},
        )

    with pytest.raises(ValueError, match="velocity.*unit="):
        motor(None)
    with pytest.warns(UserWarning, match="w.*rad/s.*rad"):
        spec = motor("rad/s")
    assert spec.descriptor.inputs["velocity"].unit == "rad/s"
    with pytest.raises(ValueError, match="velocity"), pytest.warns(UserWarning):
        motor("A")


@pytest.mark.parametrize(
    ("names", "shape", "error"),
    [
        ([("u[1]", "1"), ("u[3]", "1")], None, "contiguous"),
        ([("u[1]", "1"), ("u[2]", "V")], None, "mixed file units"),
        ([("u[1]", "1"), ("u[2]", "1")], (), "explicit shape"),
        ([("u[1]", "1"), ("u[2]", "1")], (3,), "explicit shape"),
        ([("u", "1"), ("u[1]", "1")], None, "both scalar"),
        ([("u1", "1"), ("u[1]", "1")], None, "ambiguous"),
        ([("other", "1")], None, "missing outputs"),
    ],
)
def test_ambiguous_and_inconsistent_groups_fail_early(tmp_path, names, shape, error):
    path = resource(tmp_path, [("output", n, unit) for n, unit in names])
    with pytest.raises(ValueError, match=error):
        ac.ExternalController(
            backend=ac.MRDF(path), inputs={}, outputs={"duty": ac.OutputPort("u", shape=shape)}
        )


def test_explicit_scalar_and_indexed_component_preserve_file_names(tmp_path):
    backend = ac.MRDF(
        resource(
            tmp_path, [("output", "u", None), ("output", "u[1]", None), ("output", "u[2]", None)]
        )
    )
    controller = ac.ExternalController(
        backend=backend,
        inputs={},
        outputs={"duty": ac.OutputPort("u", shape=()), "diag": ac.OutputPort("u[2]")},
    )
    assert variables(controller.outputs["duty"]) == ("u",)
    assert variables(controller.outputs["diag"]) == ("u[2]",)


class MetadataAdapter(ac.FileAdapter):
    def port_metadata(self, resource):
        return {"inputs": {"u[1]": None, "u[2]": None}, "outputs": {"T": "N.m"}}

    def validate(self, resource, descriptor):
        assert descriptor.inputs["duty"].shape == (2,)

    def evaluate(self, resource, inputs, memory, dt):
        return ac.ExternalResult({"T": inputs["u[2]"] - inputs["u[1]"]})


class ControlLaw(ac.ExternalBackend):
    def evaluate(self, inputs, memory, dt):
        return ac.ExternalResult({"d[1]": inputs["ref[1]"], "d[2]": inputs["ref[2]"]})


def test_adapter_metadata_and_connection_inference_do_not_mutate_templates():
    c = ac.ExternalController(
        backend=ControlLaw(),
        inputs={"target": ac.InputPort("ref", default=(0.1, 0.3))},
        outputs={"duty": ac.OutputPort("d")},
    )
    model = ac.ExternalModel(
        type_id="test.device",
        backend=ac.CustomDLL("opaque.dll", adapter=MetadataAdapter()),
        mechanical_port=ac.RotationalPort(),
        inputs={"duty": ac.InputPort("u", source="controller.duty")},
        outputs={"torque": ac.OutputPort("T")},
    )
    b, joint = arm()
    h = b.add_actuator(joint=joint, model=model, controller=c)
    assert h.controller.outputs["duty"].shape == (2,)
    assert c.outputs["duty"].shape == ()
    m = b.finalize()
    a, out, control = m.state(), m.state(), m.control()
    h.step(a, out, control, dt=0.001)
    assert out.actuator(h).effort == pytest.approx(0.2)
    with pytest.raises(ValueError, match="requires 2"):
        control.set_actuator(h, target=(2,))

    b, joint = arm()
    strict = replace(c, outputs={"duty": ac.OutputPort("d", shape=())})
    b.add_actuator(joint=joint, model=model, controller=strict)
    with pytest.raises(TypeError, match="incompatible controller"):
        b.finalize()


def test_unknown_custom_unit_requires_a_declaration_without_metadata():
    model = ac.ExternalModel(
        type_id="test.mystery",
        backend=ControlLaw(),
        mechanical_port=ac.RotationalPort(),
        inputs={"unknown": ac.InputPort("X")},
        outputs={"torque": ac.OutputPort("T")},
    )
    b, joint = arm()
    b.add_actuator(joint=joint, model=model)
    with pytest.raises(ValueError, match="cannot infer unit.*X"):
        b.finalize()


@pytest.mark.parametrize("source", ["controller.duty", None])
def test_linear_feedback_and_vector_controller_output_are_inferred_at_binding(source):
    controller = ac.ExternalController(
        backend=ControlLaw(),
        inputs={"speed": ac.InputPort("v", source="motion.velocity")},
        outputs={"duty": ac.OutputPort("d", shape=(2,))},
    )
    model = ac.ExternalModel(
        type_id="test.cylinder",
        backend=ControlLaw(),
        mechanical_port=ac.TranslationalPort(),
        inputs={"duty": ac.InputPort("u", source=source)},
        outputs={"force": ac.OutputPort("F")},
    )
    b = sim.ModelBuilder()
    arm_id = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    slide = b.lookup(arm_id, "joint", "slide")
    drive = b.add_actuator(model=model, controller=controller, joint=slide)
    assert drive.controller.inputs["speed"].unit == "m/s"
    assert drive.model.descriptor.inputs["duty"].shape == (2,)
    assert model.descriptor.inputs["duty"].shape == ()
    b.finalize()


@pytest.mark.parametrize("options", [{"shape": (True,)}, {"shape": (1.0,)}, {"unit": ""}])
def test_manifest_does_not_mask_invalid_user_declaration(tmp_path, options):
    backend = ac.MRDF(resource(tmp_path, [("output", "x[1]", "V")]))
    with pytest.raises(ValueError, match="shape|unit"):
        ac.ExternalController(
            backend=backend, inputs={}, outputs={"voltage": ac.OutputPort("x", **options)}
        )


def test_feedback_from_mixed_mechanical_ports_uses_each_axis_unit():
    model = ac.ExternalModel(
        type_id="demo.axis",
        backend=ControlLaw(),
        mechanical_ports={"lift": ac.TranslationalPort(), "turn": ac.RotationalPort()},
        inputs={"duty": ac.InputPort("u", source="controller.duty")},
        outputs={"lift.force": ac.OutputPort("F"), "turn.torque": ac.OutputPort("T")},
    )
    controller = ac.ExternalController(
        backend=ControlLaw(),
        inputs={
            "load": ac.InputPort("f", source="model.lift.force"),
            "resistance": ac.InputPort("t", source="model.turn.torque"),
            "speed": ac.InputPort("v", source="motion.lift.velocity"),
            "rate": ac.InputPort("w", source="motion.turn.velocity"),
        },
        outputs={"duty": ac.OutputPort("d")},
    )
    b = sim.ModelBuilder()
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    drive = b.add_actuator(
        model=model,
        controller=controller,
        transmissions={
            "lift": ac.Direct(b.lookup(robot, "joint", "slide")),
            "turn": ac.Direct(b.lookup(robot, "joint", "yaw")),
        },
    )
    b.finalize()
    assert {key: p.unit for key, p in drive.controller.inputs.items()} == {
        "load": "N",
        "resistance": "N*m",
        "speed": "m/s",
        "rate": "rad/s",
    }
