"""Cold readback of the model arrays used by the native contact solver."""


def read_geom_contact(model, geom):
    if type(geom) is not int or not 0 <= geom < model.ngeom:
        raise ValueError("geometry contact index is outside the model")
    friction = model.geom_friction.numpy()[0, geom].tolist()
    return {
        "material": dict(zip(("mu", "mu_torsional", "mu_rolling"), friction, strict=True)),
        "contact": {
            "condim": int(model.geom_condim.numpy()[geom]),
            "priority": int(model.geom_priority.numpy()[geom]),
            "solref": model.geom_solref.numpy()[0, geom].tolist(),
            "solimp": model.geom_solimp.numpy()[0, geom].tolist(),
            "solmix": float(model.geom_solmix.numpy()[0, geom]),
            "margin": float(model.geom_margin.numpy()[0, geom]),
            "gap": float(model.geom_gap.numpy()[0, geom]),
        },
    }
