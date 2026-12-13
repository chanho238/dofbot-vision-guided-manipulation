"""Offline checks using the development snapshot and isolated field examples."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
import summarize_results as audit
import evaluate_trials as field


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.audit()

    def test_flow(self):
        self.assertEqual(self.data['flow'], dict(raw=664, simulated=21, stopped=43,
                         development=600, december=383, auto=313, point=31, evaluated=282))
        self.assertEqual(len(self.data['run']),46)

    def test_outcome_partition(self):
        total = self.data['total']
        self.assertEqual((total['motion'],total['success']), (266,167))
        for key in ('run','cell','object','task'):
            self.assertEqual(sum(i['n'] for i in self.data[key].values()),282)
            for x in self.data[key].values():
                self.assertEqual(x['motion'], x['rejected']+x['missing']+x['success'])
                self.assertEqual(x['success'],x['source_empty']+x['target_seen'])

    def test_episodes(self):
        ranges = self.data['command_ranges_deg']
        self.assertEqual(len(ranges),15)
        for item in ranges.values():
            self.assertTrue(all(item[j]==0 for j in (0,2,3,4)))
            self.assertTrue(24 <= round(item[1]) <= 34)

    def test_results_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit.rebuild(Path(tmp))
            expected = ROOT/'results'
            for name in ('summary.json','cell.csv','object.csv','task.csv',
                         'development_by_day.csv','overview.svg','commands.svg'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(expected/name).read_bytes(),name)


class FieldTests(unittest.TestCase):
    def test_no_measurements(self):
        self.assertIsNone(audit.wilson(0,0))
        self.assertIsNone(field.verify([])['agreement_pct'])
        self.assertIsNone(field.retry([])['after_first_failure']['pct'])
        self.assertEqual(field.policy([])['assigned'],{})

    def test_allocations(self):
        rows=field.read(ROOT/'04_policy_evaluation/policy_trials.csv')
        self.assertEqual(len(rows),45)
        for group in audit.split(rows,'position').values():
            self.assertEqual([len(g) for g in audit.split(group,'assigned').values()],[5]*3)
        self.assertEqual(len(field.read(ROOT/'05_visual_failure_recovery/retry.csv')),15)

    def test_fallback_and_consistency(self):
        row=dict(trial='test',position='left',repeat='1',assigned='hybrid',
                 executed='full_ik',model='example',lifted='1',placed='1',elapsed_s='')
        data=field.policy([row])
        self.assertEqual(data['matched_only'],{})
        self.assertEqual(data['assigned']['hybrid']['changed_or_failed'],1)
        with self.assertRaises(ValueError):
            field.policy([dict(row,lifted='0')])
        with self.assertRaises(ValueError):
            field.policy([row,row])

    def test_independent_labels(self):
        rows=[dict(game='test',attempt=str(i),object='x',motion=m,human=h,system=s)
              for i,(m,h,s) in enumerate(['111','110','101','100',('1','1','NA'),('0','0','NA')])]
        d=field.verify(rows)
        self.assertEqual([d[k] for k in ('TP','FP','FN','TN','motion_failure','missing')],[1]*6)
        self.assertEqual(d['agreement_pct'],50)

    def test_conditional_recovery(self):
        rows=[dict(game=str(i),position='right',repeat=str(i),first_success=a,
                   adjusted=b,final_success=c) for i,(a,b,c) in enumerate(['101','011','000'],1)]
        d=field.retry(rows)
        self.assertEqual(d['after_first_failure']['pct'],50)
        self.assertEqual(d['among_adjusted']['pct'],100)
        with self.assertRaises(ValueError):
            field.retry([dict(rows[0],final_success='0')])


if __name__ == '__main__':
    unittest.main()
