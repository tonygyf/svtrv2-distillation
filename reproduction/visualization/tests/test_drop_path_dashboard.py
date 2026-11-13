import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class DropPathDashboardTests(unittest.TestCase):
    def test_live_queue_and_archives(self):
        client=TestClient(app)
        self.assertIn('DropPath · 双前向机制对照',client.get('/focused').text)
        self.assertIn('条件式知识迁移',client.get('/focused?view=conditional-kd').text)
        result=client.get('/api/drop-path-factorial').json()
        self.assertEqual(len(result['progress']['jobs']),14)
        self.assertEqual(result['diagnostic']['max_parameter_abs'],0)
        self.assertEqual(client.get('/api/drop-path-factorial/curves?seed=7').status_code,400)
        curves=client.get('/api/drop-path-factorial/curves?seed=42').json()
        self.assertEqual(set(curves),{'e1-default','dual-default','e1-zero','dual-zero'})


if __name__=='__main__':unittest.main()
