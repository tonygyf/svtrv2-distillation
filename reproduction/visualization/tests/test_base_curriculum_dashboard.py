import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class BaseCurriculumDashboardTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)

    def test_current_page_and_old_archive(self):
        self.assertIn('Base→Tiny',self.client.get('/focused').text)
        self.assertIn('Dev837 · 机制诊断',self.client.get('/focused?view=explore70').text)

    def test_datasets_remain_separate(self):
        r=self.client.get('/api/base-curriculum').json()
        self.assertEqual(r['estr']['samples'],60)
        old=self.client.get('/api/explore70').json()['independent_validation']
        self.assertFalse(old['model_scores_generated'])
        self.assertTrue(old['latest_evaluation']['score_exposed'])
        self.assertFalse(old['latest_evaluation']['fresh_blind_test_eligible'])
        self.assertTrue(all(x['n']==3 for x in r['summary']['last'] if not x['code'].startswith('KD-')))
        self.assertTrue(all(x['samples']==837 for x in r.get('rows',[]) if 'samples' in x))

    def test_error_image_allowlist(self):
        self.assertEqual(self.client.get('/api/base-curriculum/estr-image?sample_id=../config').status_code,404)
        r=self.client.get('/api/base-curriculum/estr-errors?candidate=Order-Reverse&control=Domain-L&seed=42')
        self.assertEqual(r.status_code,200);rows=r.json()['rows'];self.assertGreater(len(rows),0)
        image=self.client.get('/api/base-curriculum/estr-image',params={'sample_id':rows[0]['sample_id']})
        self.assertEqual(image.status_code,200);self.assertTrue(image.headers['content-type'].startswith('image/'))


if __name__=='__main__':unittest.main()
