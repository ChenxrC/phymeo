"""Cycles end-to-end material test. Set PHYMEO_TEST_BLENDER to a headless Blender 4.5 binary."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_cycles_pixel_footprint_material(tmp_path):
    import pytest
    blender = os.environ.get("PHYMEO_TEST_BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("set PHYMEO_TEST_BLENDER to run the Cycles material integration")
    subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(Path(__file__).resolve()), "--", str(tmp_path)],
                   check=True, timeout=180)


def run_blender(tmp):
    import bpy
    import numpy as np
    from phymeo_rendering.adapters.cycles_specular import install_specular_antialiasing

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = 48
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Raw"
    bpy.ops.object.camera_add(location=(0,0,2))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2
    scene.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=4)
    mat = bpy.data.materials.new("Two independent lobes")
    mat.use_nodes = True
    bpy.context.object.data.materials.append(mat)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = .2
    bsdf.inputs["Coat Roughness"].default_value = .07
    coords = nodes.new("ShaderNodeTexCoord")
    tex = nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.new("Unresolved alternating normal",width=64,height=64,float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    tex.image = image
    tex.interpolation = "Closest"
    link(coords.outputs["Object"], tex.inputs["Vector"])
    nmap=nodes.new("ShaderNodeNormalMap")
    link(tex.outputs["Color"],nmap.inputs["Color"])
    link(nmap.outputs["Normal"],bsdf.inputs["Normal"])
    raw = np.ones((64,64,4),dtype=np.float32)
    raw[...,0],raw[...,1],raw[...,2]=.9,.5,.8
    raw[:,1::2,0]=.1
    image.pixels.foreach_set(raw.ravel())
    image.update()
    handle = install_specular_antialiasing(mat,scene=scene)
    assert len(handle.groups)==1
    assert bsdf.inputs["Coat Roughness"].is_linked is False
    assert install_specular_antialiasing(mat,scene=scene).groups==handle.groups
    # Route the actual filtered GGX roughness through emission as a quantitative AOV.
    emit=nodes.new("ShaderNodeEmission")
    link(bsdf.inputs["Roughness"].links[0].from_socket,emit.inputs["Color"])
    link(emit.outputs[0], nodes.get("Material Output").inputs["Surface"])
    def observe(filename):
        handle.update_camera(scene)
        bpy.ops.render.render()
        # save_render accepts a literal path, including sandbox temp names with braces.
        bpy.data.images["Render Result"].save_render(str(tmp/filename), scene=scene)
        result = bpy.data.images.load(str(tmp/filename))
        result.colorspace_settings.name = "Non-Color"
        pixels=np.empty(48*48*4,dtype=np.float32)
        result.pixels.foreach_get(pixels)
        bpy.data.images.remove(result)
        return pixels.reshape(48,48,4)[6:-6,6:-6,0]
    # A single pixel spans >2 texels for the ortho camera and sees both directions.
    assert observe("unresolved.png").mean() > .58
    # The same texture now spans less than one texel per pixel.
    camera.data.ortho_scale=.2
    assert abs(observe("resolved.png").mean()-.2) < .015
    # Even a large footprint on a constant, tilted unit-normal field keeps roughness.
    raw[:,1::2,0]=.9
    image.pixels.foreach_set(raw.ravel())
    image.update()
    camera.data.type = "PERSP"
    camera.location.z = 4
    assert abs(observe("constant.png").mean()-.2) < .015

    # At magnification non-unit, spatially varying painted vectors must preserve
    # the exact Cycles strength response. Compare normal.x against the original
    # node under the same camera; nonlinear direction/strength changes are visible.
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = .2
    raw[:,::2,:3] = (.82, .55, .62)
    raw[:,1::2,:3] = (.64, .51, .75)
    image.pixels.foreach_set(raw.ravel())
    image.update()
    aa_group = handle.groups[0]
    aa_group.inputs["Strength"].default_value = .47
    nmap.inputs["Strength"].default_value = .47
    measure = nodes.new("ShaderNodeVectorMath")
    measure.operation = "DOT_PRODUCT"
    measure.inputs[1].default_value = (1,0,0)
    link(measure.outputs["Value"],emit.inputs["Color"])
    link(nmap.outputs["Normal"],measure.inputs[0])
    reference = observe("authored-normal.png")
    link(aa_group.outputs["Normal"],measure.inputs[0])
    actual = observe("resolved-normal.png")
    assert reference.max()-reference.min() > .05
    assert np.abs(reference-actual).max() < .005
    # Authoring a coat map independently enables its own roughness group.
    link(nmap.outputs[0],bsdf.inputs["Coat Normal"])
    both=install_specular_antialiasing(mat,scene=scene)
    assert len(both.groups)==2
    coat=bsdf.inputs["Coat Roughness"].links[0].from_node
    assert abs(coat.inputs["Roughness"].default_value-.07)<1e-6


if __name__=="__main__":
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
    run_blender(Path(sys.argv[-1]))
