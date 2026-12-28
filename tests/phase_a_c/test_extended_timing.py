from pathlib import Path
import tempfile
import unittest
import numpy as np

from tests.phase_a_c import test_extended_holdout as fixture
from extended.final import prepare_models
from extended.timing import profile_batch,verify_timing


class TimingSessionTests(unittest.TestCase):
    def test_raw_session_measurements_reconstruct_summary_without_final_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);helper=fixture.HoldoutIsolationTests()
            bundle,_=helper.prepare(root)
            destination,protocol,_=helper.freeze(root,bundle,extra={
                'timing':dict(warmups=1,calls=4,sessions=2,min_gap_seconds=0)})
            prepare_models(destination,protocol,{'fixture':bundle},resume=False)
            for session in range(2):
                result=profile_batch(destination,protocol,{'fixture':bundle},session=session,resume=False)
                for row in result['measurements']:
                    self.assertEqual(row['median_us'],float(np.median(row['raw_us'])))
            summary=verify_timing(destination,protocol)
            self.assertEqual(summary['sessions'],2)
            self.assertEqual(summary['scope'],'SYNTHETIC_EXECUTION_ONLY')
            self.assertFalse((bundle.directory.parent/'final_access_registry.json').exists())


if __name__=='__main__':
    unittest.main()
