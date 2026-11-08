"""Current-stage SwanLab sidebar plus preserved historical project."""
import json,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
HUB=Path('/home/gyf/experiment_hub')
for _ in range(20):
    state=json.loads((HUB/'reports/native-alignment-sync.json').read_text());assert not state['errors']
    api=json.load(urllib.request.urlopen('http://127.0.0.1:5098/api/v1/project'))['data'];experiments=api['experiments']
    if len(experiments)==len(state['sources'])>=1 and all(r['status']==1 for r in experiments):break
    time.sleep(.5)
else:raise AssertionError('Current native sync did not settle')
lookup={r['run_id'].rsplit('-',1)[-1]:r for r in experiments}
for r in state['sources'].values():
    assert r['code'].startswith(('Aligned-','Domain-','StageAux-','Order-','End-'))
    actual=lookup[r['run_id']];assert actual['name']==r['name'] and actual['status']==1
    assert actual['config']['source_file']['value']==str(Path(r['folder'])/'events.jsonl')
archive=HUB/'swanlog/svtrv2-distillation';assert len(list(archive.glob('run-*')))>=95
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');page.wait_for_selector('#ocr-native-research iframe')
    page.get_by_placeholder('Search Lab...').fill('Aligned-E1');page.get_by_text('Aligned-E1 s42 | 官方组件对齐·监督基线 · TextZoom',exact=True).first.wait_for(state='visible')
    page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-aligned-sidebar.png'),full_page=True)
    page.get_by_text('Aligned-E1 s42 | 官方组件对齐·监督基线 · TextZoom',exact=True).first.click();page.wait_for_url('**/experiment/**',timeout=15000);page.locator('.chart-container').first.wait_for(state='visible')
    assert not errors,errors;browser.close()
print(f'PASS: {len(experiments)} current-stage histories visible; archive retained at {archive}')
