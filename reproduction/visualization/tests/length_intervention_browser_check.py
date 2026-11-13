"""Real SwanLab current page: provenance, fixed reduction trial and archive."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard/length-intervention')
OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1560,'height':1080});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    frame=page.frame_locator('#ocr-native-research iframe')
    frame.locator('h1').wait_for()
    child=next(f for f in page.frames if 'focused' in f.url)
    child.goto('http://100.88.81.10:5094/research/focused?view=length-intervention&embed=1',wait_until='networkidle')
    child.wait_for_function("data && charts.validation && charts.gradient")
    assert '长度归一化干预' in frame.locator('h1').inner_text()
    assert 'Codex助手' in frame.locator('main').inner_text()
    assert child.evaluate("charts.validation.getOption().series.length") == 3
    assert child.evaluate("charts.gradient.getOption().series.length") == 2
    if child.evaluate("data.status==='complete'"):
        assert frame.locator('#summary tbody tr').count()==3
        assert frame.locator('#paired tbody tr').count()==3
        child.wait_for_function("document.querySelector('#figure').complete && document.querySelector('#figure').naturalWidth>0")
    assert 'DropPath 2×2' in page.locator('#ocr-bridge-toolbar').inner_text()
    page.screenshot(path=str(OUT/'swanlab-length-intervention.png'),full_page=True)
    assert not errors,errors
    result=dict(status='passed',native_swanlab_embed=True,source_provenance_visible=True,three_method_curves=True,gradient_curves=True,browser_errors=errors)
    (OUT/'browser-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result));browser.close()
