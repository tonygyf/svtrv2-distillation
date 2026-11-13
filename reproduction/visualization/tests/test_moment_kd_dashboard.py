import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class MomentDashboardTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)

    def test_fixed_candidate_and_legacy_archive(self):
        self.assertIn('原KD保留',self.client.get('/focused?view=moment-kd').text)
        self.assertIn('长度归一化干预',self.client.get('/focused?view=length-intervention').text)
        data=self.client.get('/api/moment-kd').json()
        self.assertEqual([r['seed'] for r in data['progress']['jobs']],[42,43,44])
        self.assertGreater(data['calibration']['beta'],0)
        self.assertGreater(data['calibration']['gamma'],0)
        self.assertEqual(data['normalization_control']['status'],'complete')
        for key in ['protocol','calibration']:
            self.assertEqual(self.client.get('/api/moment-kd/export.'+key).status_code,200)

    def test_scopes_and_paired_inputs(self):
        self.assertEqual(self.client.get('/api/moment-kd/curves?seed=99').status_code,400)
        self.assertEqual(self.client.get('/api/moment-kd/errors?control=../bad').status_code,400)
        self.assertEqual(self.client.get('/api/moment-kd/errors?kind=final').status_code,400)
        curves=self.client.get('/api/moment-kd/curves').json()
        self.assertEqual(len(curves),4)
        self.assertIn('Moment-Reverse-Base',curves)
        self.assertEqual(len([r for r in curves['KD-Reverse-Base'] if r['event']=='validation']),30)


if __name__=='__main__':unittest.main()
