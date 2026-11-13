"""Current SwanLab iframe, bar/curve split, archives and error samples."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard/moment-kd')
OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1560,'height':1080});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    frame=page.frame_locator('#ocr-native-research iframe');frame.locator('h1').wait_for()
    child=next(f for f in page.frames if 'focused' in f.url)
    child.goto('http://100.88.81.10:5094/research/focused?view=moment-kd&embed=1',wait_until='networkidle')
    child.wait_for_function('data && charts.validation && charts.gradient && charts.wordbar')
    assert '原KD保留' in frame.locator('h1').inner_text()
    assert 'DropPath 2×2' in page.locator('#ocr-bridge-toolbar').inner_text()
    assert child.evaluate('charts.validation.getOption().series.length')==4
    assert child.evaluate("charts.wordbar.getOption().series[0].type")=='bar'
    assert child.evaluate("charts.cerbar.getOption().series[0].type")=='bar'
    if child.evaluate("data.status==='complete'"):
        assert frame.locator('#summary tbody tr').count()==4
        assert frame.locator('#paired tbody tr').count()==3
        assert frame.locator('#estr tbody tr').count()==3
        assert frame.locator('#errors tbody tr').count()>0
        frame.locator('#errors img').first.scroll_into_view_if_needed()
        child.wait_for_function("(()=>{const i=document.querySelector('#errors img');return i.complete&&i.naturalWidth>0})()")
    page.screenshot(path=str(OUT/'swanlab-moment-kd.png'),full_page=True)
    assert not errors,errors
    result=dict(status='passed',native_swanlab_embed=True,four_method_curves=True,final_metrics_bars=True,browser_errors=errors)
    (OUT/'browser-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result));browser.close()
