import unittest
from fastapi.testclient import TestClient
from reproduction.visualization.research_dashboard.service import app


class BaseCurriculumDashboardTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)

    def test_current_page_and_old_archive(self):
        self.assertIn('序列KD · 长度归一化干预',self.client.get('/focused?view=length-intervention').text)
        self.assertIn('Base→Tiny',self.client.get('/focused?view=base-curriculum').text)
        self.assertIn('Dev837 · 机制诊断',self.client.get('/focused?view=explore70').text)

    def test_datasets_remain_separate(self):
        r=self.client.get('/api/base-curriculum').json()
        self.assertEqual(r['estr']['samples'],60)
        self.assertTrue(r['estr']['new_models_included'])
        self.assertEqual(r['estr']['new_evaluations'],12)
        self.assertEqual(r['estr']['reused_evaluations'],9)
        self.assertEqual(len(r['estr']['summary']),7)
        self.assertTrue(all(len(x['per_seed'])==3 for x in r['estr']['comparisons']))
        old=self.client.get('/api/explore70').json()['independent_validation']
        self.assertFalse(old['model_scores_generated'])
        self.assertTrue(old['latest_evaluation']['score_exposed'])
        self.assertFalse(old['latest_evaluation']['fresh_blind_test_eligible'])
        self.assertTrue(all(x['n']==3 for x in r['summary']['last'] if not x['code'].startswith('KD-')))
        self.assertTrue(all(x['samples']==837 for x in r.get('rows',[]) if 'samples' in x))

    def test_error_image_allowlist(self):
        self.assertEqual(self.client.get('/api/base-curriculum/estr-image?sample_id=../config').status_code,404)
        r=self.client.get('/api/base-curriculum/estr-errors?candidate=KD-Reverse-Base&control=Order-Reverse&seed=42')
        self.assertEqual(r.status_code,200);rows=r.json()['rows'];self.assertGreater(len(rows),0)
        image=self.client.get('/api/base-curriculum/estr-image',params={'sample_id':rows[0]['sample_id']})
        self.assertEqual(image.status_code,200);self.assertTrue(image.headers['content-type'].startswith('image/'))
        self.assertEqual(self.client.get('/api/base-curriculum/estr-errors?candidate=../config').status_code,400)
        for kind in ['estr','estr-paired','estr-per-seed','estr-errors','estr-figure','estr-original']:
            self.assertEqual(self.client.get('/api/base-curriculum/export.'+kind).status_code,200)

    def test_fixed_last_attribution_and_exports(self):
        a=self.client.get('/api/base-curriculum').json()['attribution']
        self.assertEqual(a['all_optimal_paths_positive_pairs'],12)
        self.assertEqual(len(a['mean_pairs']),4)
        self.assertEqual(len(a['teacher_summary']),6)
        self.assertTrue(all(r['predicted_characters_delta']<0 for r in a['mean_pairs']))
        self.assertEqual(self.client.get('/api/base-curriculum/attribution-figure?kind=../config').status_code,400)
        self.assertEqual(self.client.get('/api/base-curriculum/attribution-figure?kind=summary').headers['content-type'],'image/png')
        for kind in ['attribution-report','attribution-paired','attribution-dev-matrix','attribution-estr-matrix']:
            self.assertEqual(self.client.get('/api/base-curriculum/export.'+kind).status_code,200)


if __name__=='__main__':unittest.main()
