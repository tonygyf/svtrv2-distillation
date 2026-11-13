"""One check of the real current SwanLab page, no training involved."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard/conditional-kd')
OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1560,'height':1080});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    frame=page.frame_locator('#ocr-native-research iframe');frame.locator('h1').wait_for()
    child=next(f for f in page.frames if 'focused' in f.url)
    child.goto('http://100.88.81.10:5094/research/focused?view=conditional-kd&embed=1',wait_until='networkidle')
    child.wait_for_function('data && charts.validation && charts.selection && charts.words')
    assert '条件式知识迁移' in frame.locator('h1').inner_text()
    assert child.evaluate('charts.validation.getOption().series.length')==3
    assert child.evaluate("charts.words.getOption().series[0].type")=='bar'
    if child.evaluate("data.status==='complete'"):
        assert frame.locator('#summary tbody tr').count()==3
        assert frame.locator('#paired tbody tr').count()==2
        frame.locator('#errors img').first.scroll_into_view_if_needed()
        child.wait_for_function("(()=>{const i=document.querySelector('#errors img');return i.complete&&i.naturalWidth>0})()")
    assert not errors,errors
    page.screenshot(path=str(OUT/'swanlab-conditional-kd.png'),full_page=True)
    (OUT/'browser-check.json').write_text(json.dumps(dict(status='passed',bars=True,curves=True,browser_errors=errors),indent=2)+'\n')
    print('PASS: current pilot, bars, curves, errors');browser.close()
