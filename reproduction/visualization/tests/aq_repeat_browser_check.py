"""Check diagnosis and replication on the existing single SwanLab page."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

DEST=Path('/home/gyf/experiment_hub/reports/research-dashboard/aq-repeat');DEST.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1560,'height':1080});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.locator('#diagnosisPanel').wait_for(state='visible');frame.locator('#trainingGroups tbody tr').first.wait_for()
    child=next(f for f in page.frames if 'focused' in f.url)
    assert 'seed43、44' in frame.locator('#protocolText').inner_text()
    assert frame.locator('#trainingGroups tbody tr').count()==3
    assert '净减少 15 个编辑' in frame.locator('#diagnosisText').inner_text()
    options=child.evaluate("charts.tradeoff.getOption()")
    assert all(s['type']=='bar' for s in options['series'])
    assert sorted(options['series'][0]['data'])==[-8,9,14]
    assert child.evaluate("charts.words.getOption().series[0].type")=='bar'
    frame.locator('#pair').select_option('AQ-Rank/AQ-Shuffle');frame.locator('#errors img').first.wait_for()
    child.wait_for_function("document.querySelector('#errors img').complete && document.querySelector('#errors img').naturalWidth>0")
    frame.locator('#scope').select_option('three');assert frame.locator('#summary tbody tr').count()>=6
    page.screenshot(path=str(DEST/'swanlab-aq-repeat.png'),full_page=True)
    assert not errors,errors
    result=dict(status='passed',single_page_replication=True,diagnostic_edit_decomposition=True,training_groups_separate=True,final_metric_bars=True,real_error_images=True,browser_errors=errors)
    (DEST/'browser-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));browser.close()
