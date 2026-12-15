"""Verify the public raw-capture graph in a real headless Blender."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

def test_cycles_raw_direct_capture_graph(tmp_path):
    import pytest
    blender = os.environ.get('PHYMEO_TEST_BLENDER') or shutil.which('blender')
    if not blender:
        pytest.skip('set PHYMEO_TEST_BLENDER to check the actual compositor graph')
    subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code','1',
                    '--python',str(Path(__file__).resolve()),'--',str(tmp_path)],check=True,timeout=90)

def run(directory):
    import bpy
    from phymeo_rendering.adapters.cycles_passes import configure_specular_capture, camera_pose

    for raw, coverage in ((False, False), (True, False), (True, True)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene=bpy.context.scene
        scene.render.engine='CYCLES'
        bpy.ops.object.camera_add()
        scene.camera=bpy.context.object
        objects=configure_specular_capture(scene, directory, raw_direct=raw, object_cryptomatte=coverage)
        output=next(n for n in scene.node_tree.nodes if n.type=='OUTPUT_FILE')
        ports={slot.name:socket.links[0].from_socket for slot,socket in zip(output.layer_slots,output.inputs)}
        usual={'Beauty','Specular','Residual','Position','Object','Depth','Normal','Roughness'}
        extra={'RawDirect','RawIndirect','SpatialIndirect','DenoisingAlbedo','DenoisingNormal'}
        expected = usual | extra if raw else usual
        if coverage:
            crypto = {'CryptoObject00', 'CryptoObject01', 'CryptoObject02'}
            expected |= crypto
            assert output.format.color_depth == '32'
            assert all(ports[key].name == key for key in crypto)
        assert set(ports) == expected
        if raw:
            for key,pass_name in [('RawDirect','GlossDir'),('RawIndirect','GlossInd')]:
                node=ports[key].node
                assert node.blend_type=='MULTIPLY' and not node.use_clamp
                assert node.inputs[1].links[0].from_socket.name==pass_name
                assert node.inputs[2].links[0].from_socket.name=='GlossCol'
            dn=ports['SpatialIndirect'].node
            assert dn.type=='DENOISE'
            assert dn.inputs['Image'].links[0].from_socket==ports['RawIndirect']
            assert dn.inputs['Normal'].links[0].from_socket==ports['DenoisingNormal']
            assert dn.inputs['Albedo'].links[0].from_socket==ports['DenoisingAlbedo']
        scene.render.resolution_x,scene.render.resolution_y=128,64
        scene.render.resolution_percentage=100
        scene.render.use_border=True
        scene.render.use_crop_to_border=True
        scene.render.border_min_x,scene.render.border_max_x=.125,.875
        scene.render.border_min_y,scene.render.border_max_y=.25,.875
        pose=camera_pose(scene,objects)
        assert pose['size']==[128,64] and pose['top_down_crop_xyxy']==[16,8,112,48]

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    run(Path(sys.argv[-1]))
