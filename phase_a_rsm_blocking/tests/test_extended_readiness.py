from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from extended.common import RunEvidence,atomic_json,digest,timed_cases
from extended.readiness import verify_responses,verify_readiness


class ReadinessTests(unittest.TestCase):
    def test_short_timed_diagnostics_only_include_the_matched_pair(self):
        protocol=dict(methods=['Planned_CCD','Sequential_CCD_GP','Random_Search'],
                      time_fractions=[.25,1.],all_timed_methods=False)
        self.assertEqual(len(timed_cases(protocol)),5)
        self.assertNotIn(('Random_Search',.25),timed_cases(protocol))

    def test_response_rmse_is_reconstructed_from_raw_replicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            protocol=dict(splits=1,seeds=1,datasets={'fixture':{}},response_checks=dict(global_points=1,local_points=1,replicates=2))
            frozen={'protocol_sha256':digest(protocol)}
            run=RunEvidence(root/'response_checks/fixture/split_00/seed_00',
                dict(protocol=protocol,freeze_sha256=digest(frozen)),['fixture',0,0,'response_checks'])
            targets=[];assessments=[]
            for region in ['global','local']:
                for repeat,value in enumerate([1.,3.]):
                    run.write(f'{region}_0000_repeat_{repeat:02d}',dict(coded=[0.]*4,val_loss=value))
                targets.append(dict(region=region,coded=[0.]*4,response_values=[1.,3.],mean=2.))
                assessments.append(dict(region=region,status='OBSERVED',predictions=[1.],standard_deviations=[1.],
                    observed_mean=[2.],rmse=1.,coverage95=1.,interval_critical_value=1.96))
            payload=dict(targets=targets,assessments=assessments)
            run.write('summary',payload)
            response=dict(protocol_sha256=digest(protocol),freeze_sha256=digest(frozen),
                records=[dict(dataset='fixture',split_id=0,seed_id=0,**payload)])
            atomic_json(root/'response_analysis.json',response)
            verify_responses(root,protocol,frozen)
            response['records'][0]['assessments'][0]['rmse']=.001
            atomic_json(root/'response_analysis.json',response)
            with self.assertRaisesRegex(ValueError,'differs from raw'):
                verify_responses(root,protocol,frozen)

    def test_readiness_cannot_be_issued_for_a_pilot(self):
        with self.assertRaisesRegex(ValueError,'only.*full'):
            verify_readiness(Path('not-used'),dict(mode='pilot'),{})


if __name__=='__main__':
    unittest.main()
