"""Regression for production probe instrumentation after multiline main guards."""
from pathlib import Path
import unittest
from test_native_dielectric_shadow_precision_device import replace_camera_probe_main

BODY='vec3 probeResult=residentDielectricShadow(vec3(0),vec3(0,0,-1),2.0);'
MAIN='void main(){'+BODY+'if(u.options.w < -1.0)probeResult+=residentDielectricCameraRadiance();rgb=vec4(probeResult,1);}'
class ProbeRewriteTests(unittest.TestCase):
    def test_original_single_line_and_current_multiline_production_camera_branches(self):
        for branch in ('void main(){vec3 c=residentDielectricCameraRadiance();rgb=vec4(c,1);}',
          'void main(){\n#ifdef FEATURE\nif(bad)dielectricFail(8u);\n#endif\nvec3 c=residentDielectricCameraRadiance();rgb=vec4(c,1);}'):
            prefix='production helpers are retained\n#ifdef PR_DIELECTRIC_CAMERA_PASS\n'
            suffix='#else\nvoid main() { raster_sensor_contract(); }\n#endif\n'
            actual=replace_camera_probe_main(prefix+branch+'\n'+suffix,MAIN)
            self.assertEqual(actual,prefix+MAIN+'\n'+suffix)
            self.assertEqual(actual.count(BODY),1)
    def test_actual_production_helpers_and_raster_branch_are_exactly_unchanged(self):
        source=(Path(__file__).parents[1]/'src/phymeo_rendering/backends/_shaders/resident.frag').read_text()
        actual=replace_camera_probe_main(source,MAIN)
        anchor='#ifdef PR_DIELECTRIC_CAMERA_PASS\n';start=source.index(anchor)+len(anchor)
        end=source.index('#else\nvoid main()',start)
        self.assertEqual(actual[:start],source[:start]);self.assertTrue(actual.endswith(source[end:]))
        self.assertEqual(actual.count(BODY),1)
        self.assertIn('probeResult+=residentDielectricCameraRadiance()',actual)
    def test_missing_duplicate_or_wrong_camera_branch_rejects_instrumentation(self):
        for source in ('void main(){}', '#ifdef PR_DIELECTRIC_CAMERA_PASS\n'*2,
          '#ifdef PR_DIELECTRIC_CAMERA_PASS\nvoid main(){}\n#else\nvoid main(){}'):
            with self.assertRaises(ValueError):replace_camera_probe_main(source,MAIN)
    def test_measurement_cannot_remove_retention_of_production_camera_function(self):
        source='#ifdef PR_DIELECTRIC_CAMERA_PASS\nvoid main(){residentDielectricCameraRadiance();}\n#else\nvoid main(){}'
        with self.assertRaises(ValueError):replace_camera_probe_main(source,'void main(){rgb=vec4(1);}')
