box = builder.add_body(
    name="box",
    pose=ph.Pose(position=(0.0, 0.0, 1.0), rotation_xyzw=(0, 0, 0, 1)),
    mass_properties=ph.ShapeMass(target_mass=1.0),
)
builder.add_shape(box, ph.Box(half_extents=(0.1, 0.1, 0.1)),
                  name="box_collision", density=125.0)
model = builder.finalize(device=device)
