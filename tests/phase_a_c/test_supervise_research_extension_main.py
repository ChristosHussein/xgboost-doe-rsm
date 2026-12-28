import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts' / 'phase_a_c' / 'runners' / 'supervise_research_extension_main.py'

from extended.common import atomic_json
from extended.extension_main import MAIN_PROTOCOL_VERSION


class SuperviseMainExtensionTests(unittest.TestCase):
    def test_probe_mode_rejects_main_assess_and_final_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto_path = root / 'probe_proto.json'
            atomic_json(proto_path, dict(
                version=MAIN_PROTOCOL_VERSION,
                mode='probe',
                master_seed=12345,
                datasets=['abalone'],
                folds=2,
                partition_ids=[0],
                optimizer_ids=[0],
                model_schedule_ids=[0],
                primary_methods=['Planned_CCD', 'Sequential_CCD_GP'],
                initial_evaluations=28,
                checkpoints=[28, 30],
                capacity_grid=[8, 12],
                device='cpu',
                fit_threads=1,
            ))
            for forbidden in ('main_assess', 'readiness', 'final_and_analyze'):
                res = subprocess.run(
                    [sys.executable, str(SUPERVISOR),
                     '--output-dir', str(root / f'run_{forbidden}'),
                     '--protocol-file', str(proto_path),
                     '--through', forbidden],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn('Invalid --through stage', res.stderr)

    def test_operator_pause_and_status_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run'
            run_dir.mkdir()
            res_pause = subprocess.run(
                [sys.executable, str(SUPERVISOR), '--control', 'pause', '--output-dir', str(run_dir)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('Pause requested', res_pause.stdout)
            self.assertTrue((run_dir / 'operator.pause').is_file())

            res_status = subprocess.run(
                [sys.executable, str(SUPERVISOR), '--control', 'status', '--output-dir', str(run_dir)],
                capture_output=True, text=True, check=True,
            )
            payload = json.loads(res_status.stdout)
            self.assertTrue(payload['pause_requested'])


if __name__ == '__main__':
    unittest.main()
