"""Verify imported histories really exist in native sidebar and open their source curves."""
import json,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
HUB=Path('/home/gyf/experiment_hub');state=json.loads((HUB/'reports/native-textzoom-sync.json').read_text())
assert len(state['sources'])==state['discovered_formal_runs'] and len(state['sources'])>=35 and not state['errors']
api=json.load(urllib.request.urlopen('http://127.0.0.1:5098/api/v1/project'))['data'];experiments=api['experiments'];assert len(experiments)==17+len(state['sources'])
lookup={r['run_id'].rsplit('-',1)[-1]:r for r in experiments}
for r in state['sources'].values():
    actual=lookup[r['run_id']]
    assert actual['name']==r['name'] and actual['status']==1
    assert actual['config']['source_file']['value']==str(Path(r['folder'])/'events.jsonl')
original=[p.name for p in (HUB/'swanlog/svtrv2-distillation').glob('run-20261104_*')]
assert len(original)==17 and set(original)<={r['run_id'] for r in experiments}
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');page.wait_for_selector('#ocr-native-research iframe')
    search=page.get_by_placeholder('Search Lab...');search.fill('E1-SW');page.wait_for_timeout(350)
    for seed in [42,43,44,123,2024]:page.get_by_text(f'E1-SW s{seed} | 逐步冻结·无KD · TextZoom',exact=True).first.wait_for(state='visible')
    page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-native-sidebar.png'),full_page=True)
    search.fill('DLRG');page.wait_for_timeout(350)
    page.get_by_text('DLRG-v1 s42 | 字符对齐KD原型 · TextZoom',exact=True).first.click()
    page.wait_for_url('**/experiment/**',timeout=15000)
    page.locator('.chart-container').first.wait_for(state='visible')
    page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-native-dlrg-curves.png'),full_page=True)
    if sum(r['code']=='C-RelayKD' for r in state['sources'].values())==5:
        page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
        page.get_by_placeholder('Search Lab...').fill('C-RelayKD');page.wait_for_timeout(350)
        for seed in [42,43,44,123,2024]:page.get_by_text(f'C-RelayKD s{seed} | 阶段教师接力KD · TextZoom',exact=True).first.wait_for(state='visible')
        page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-native-C-sidebar.png'),full_page=True)
        page.get_by_text('C-RelayKD s42 | 阶段教师接力KD · TextZoom',exact=True).first.click()
        page.wait_for_url('**/experiment/**',timeout=15000);page.locator('.chart-container').first.wait_for(state='visible')
        page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-native-C-curves.png'),full_page=True)
    if sum(r['code']=='APCRD-Full' for r in state['sources'].values())==3:
        page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
        page.get_by_placeholder('Search Lab...').fill('APCRD-Full');page.wait_for_timeout(350)
        for seed in [42,43,44]:page.get_by_text(f'APCRD-Full s{seed} | 渐进调度+范数限制+投影 · TextZoom',exact=True).first.wait_for(state='visible')
        page.screenshot(path=str(HUB/'reports/research-dashboard/swanlab-native-APCRD-sidebar.png'),full_page=True)
        page.get_by_text('APCRD-Full s42 | 渐进调度+范数限制+投影 · TextZoom',exact=True).first.click()
        page.wait_for_url('**/experiment/**',timeout=15000);page.locator('.chart-container').first.wait_for(state='visible')
    assert not errors,errors
    browser.close()
print(f'PASS: 17 original +{len(state["sources"])} formal histories, native sidebar search and DLRG source curves')
