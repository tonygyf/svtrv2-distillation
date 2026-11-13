import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class ConditionalDashboardTests(unittest.TestCase):
    def test_current_single_pilot_and_archives(self):
        client=TestClient(app)
        self.assertIn('条件式知识迁移',client.get('/focused?view=conditional-kd').text)
        self.assertIn('原KD保留',client.get('/focused?view=moment-kd').text)
        progress=client.get('/api/conditional-kd').json()['progress']
        self.assertEqual(progress['seed'],42)
        curves=client.get('/api/conditional-kd/curves').json()
        self.assertEqual(set(curves),{'Select-Reverse-Base','Order-Reverse','KD-Reverse-Base'})
        self.assertEqual(client.get('/api/conditional-kd/errors?control=../bad').status_code,400)
        self.assertEqual(client.get('/api/conditional-kd/export.protocol').status_code,200)


if __name__=='__main__':unittest.main()
