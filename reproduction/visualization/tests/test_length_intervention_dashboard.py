import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class LengthInterventionDashboardTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)

    def test_provenance_and_fixed_protocol(self):
        self.assertIn('长度归一化干预',self.client.get('/focused?view=length-intervention').text)
        self.assertIn('Base→Tiny',self.client.get('/focused?view=base-curriculum').text)
        r=self.client.get('/api/length-intervention').json()
        self.assertEqual(r['provenance']['introduced_by'],'Codex assistant')
        self.assertEqual(r['provenance']['first_commit'][:7],'061baca')
        self.assertEqual([j['seed'] for j in r['progress']['jobs']],[42,43,44])
        self.assertGreater(r['scale'],0)
        for kind in ['protocol','provenance','provenance-json','calibration']:
            self.assertEqual(self.client.get('/api/length-intervention/export.'+kind).status_code,200)

    def test_error_and_curve_inputs_are_restricted(self):
        self.assertEqual(self.client.get('/api/length-intervention/curves?seed=99').status_code,400)
        self.assertEqual(self.client.get('/api/length-intervention/errors?control=../config').status_code,400)
        curves=self.client.get('/api/length-intervention/curves?seed=42').json()
        self.assertEqual(set(curves),{'Order-Reverse','KD-Reverse-Base','Norm-Reverse-Base'})
        self.assertEqual(len([r for r in curves['Order-Reverse'] if r['event']=='validation']),30)


if __name__=='__main__':unittest.main()
