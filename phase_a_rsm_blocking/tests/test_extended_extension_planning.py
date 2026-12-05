import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from extended.common import atomic_json, digest
from extended.extension_planning import _check_envelope, _crossed_assessment, summarize_pilot


class ExtensionPlanningTests(unittest.TestCase):
    def test_reconstructs_crossed_paired_contrasts_and_keeps_readiness_unresolved(self):
        protocol={'partition_ids':[0],'optimizer_ids':[0,1],
            'model_schedule_ids':[0,1],'methods':['Planned_CCD','Sequential_CCD_GP'],
            'checkpoints':[28]}
        rows=[]
        effects=[[1.,3.],[5.,7.]]
        for i in range(2):
            for j in range(2):
                base=10+i+j
                common=dict(label='PILOT_DEVELOPMENT_ONLY',partition_id=0,optimizer_id=i,
                    model_schedule_id=j,checkpoint_evaluations=28,assessment_rows=2,
                    labels=[0.,0.],predictions=[0.,0.])
                rows.extend([
                    dict(common,method_id='Planned_CCD',assessment_loss=base),
                    dict(common,method_id='Sequential_CCD_GP',assessment_loss=base+effects[i][j]),
                ])
        # Direct unit loss values don't represent these labels, so use paired binary
        # regression predictions whose RMSE reproduces the deliberately varied losses.
        for row in rows:
            row['labels']=[0.,0.]
            row['predictions']=[row['assessment_loss']*2**.5,0.]
        contrast=_crossed_assessment('fixture',rows,protocol,'regression')[0]
        self.assertEqual([x['adaptive_minus_planned'] for x in contrast['paired_cells']],[1.,3.,5.,7.])
        self.assertAlmostEqual(contrast['optimizer_mean_sd_conditional_on_sampled_models'],2**1.5)
        self.assertAlmostEqual(contrast['model_mean_sd_conditional_on_sampled_optimizers'],2**.5)
        self.assertAlmostEqual(contrast['interaction_residual_rms'],0.)

    def test_rejects_assessment_cells_that_do_not_reconstruct_or_complete_design(self):
        protocol={'partition_ids':[0],'optimizer_ids':[0],'model_schedule_ids':[0],
            'methods':['Planned_CCD','Sequential_CCD_GP'],'checkpoints':[28]}
        rows=[]
        for method in protocol['methods']:
            rows.append(dict(label='PILOT_DEVELOPMENT_ONLY',partition_id=0,optimizer_id=0,
                model_schedule_id=0,method_id=method,checkpoint_evaluations=28,
                assessment_loss=1.,assessment_rows=2,labels=[0.,0.],predictions=[0.,0.]))
        rows[0]['assessment_loss']=9.
        with self.assertRaisesRegex(ValueError,'does not reconstruct'):
            _crossed_assessment('fixture',rows,protocol,'regression')
        rows[0]['assessment_loss']=0.
        with self.assertRaisesRegex(ValueError,'incomplete or has unknown keys'):
            _crossed_assessment('fixture',rows[:-1],protocol,'regression')

    def test_run_evidence_rejects_modified_payload_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'record.json'
            identity={'contract_sha256':'contract','run_key':'run'}
            payload={'val_loss':1.}
            atomic_json(path,{'identity':identity,'payload':payload,'payload_sha256':digest(payload)})
            self.assertEqual(_check_envelope(path,identity),payload)
            atomic_json(path,{'identity':identity,'payload':{'val_loss':0.},
                'payload_sha256':digest(payload)})
            with self.assertRaisesRegex(ValueError,'identity/checksum'):
                _check_envelope(path,identity)

    def test_refuses_final_outcome_claims(self):
        protocol={'version':'research-extension-pilot-v1','datasets':['fixture']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            freeze={'protocol':protocol}
            atomic_json(root/'source_freeze.json',freeze)
            (root/'source_snapshot.zip').write_bytes(b'fixture snapshot')
            atomic_json(root/'measurement_contract.json',{'protocol_sha256':digest(protocol),
                'source_freeze_sha256':hashlib.sha256((root/'source_freeze.json').read_bytes()).hexdigest(),
                'source_archive_sha256':hashlib.sha256((root/'source_snapshot.zip').read_bytes()).hexdigest()})
            atomic_json(root/'fixture'/'pilot_summary.json',{'schema':'research-extension-pilot-v1',
                'status':'PILOT_RUNNABLE','final_outcomes_used':True,'assessment':{},'cases':[]})
            with self.assertRaisesRegex(ValueError,'sealed outcome'):
                summarize_pilot(root,protocol)

if __name__=='__main__': unittest.main()
