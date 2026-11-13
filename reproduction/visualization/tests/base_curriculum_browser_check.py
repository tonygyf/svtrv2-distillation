"""Check actual SwanLab embedding, separate datasets, bars and real error images."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

DEST=Path('/home/gyf/experiment_hub/reports/research-dashboard/base-curriculum')
DEST.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1560,'height':1080});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    child=next(f for f in page.frames if 'focused' in f.url)
    child.goto('http://100.88.81.10:5094/research/focused?view=base-curriculum&embed=1',wait_until='networkidle')
    frame=page.frame_locator('#ocr-native-research iframe')
    frame.locator('#summary tbody tr').first.wait_for()
    child=next(f for f in page.frames if 'focused' in f.url)
    assert 'Base→Tiny' in frame.locator('h1').inner_text()
    assert child.evaluate("charts.words.getOption().series[0].type")=='bar'
    assert frame.locator('#summary tbody tr').count()>=5
    frame.locator('#dataset').select_option('estr')
    child.wait_for_function("document.querySelector('#summary tbody').textContent.includes('反向 + Base KD') && document.querySelector('#kindLabel').hidden")
    assert frame.locator('#summary tbody tr').count()==7
    assert frame.locator('#paired tbody tr').count()==3
    assert frame.locator('#pair option').count()==7
    assert frame.locator('#pairedLink').get_attribute('href').endswith('estr-paired')
    frame.locator('#pair').select_option('KD-S1-Base/Order-Reverse')
    assert '60张' in frame.locator('#scope').inner_text()
    frame.locator('#errors img').first.wait_for()
    child.wait_for_function("document.querySelector('#errors img').complete && document.querySelector('#errors img').naturalWidth>0")
    assert child.evaluate("charts.cer.getOption().series[0].type")=='bar'
    page.screenshot(path=str(DEST/'swanlab-estr.png'),full_page=True)
    frame.locator('#dataset').select_option('dev')
    child.wait_for_function("!document.querySelector('#kindLabel').hidden && document.querySelectorAll('#summary tbody tr').length===9")
    child.wait_for_function("(()=>{const i=document.querySelector('#errors img');return i && i.src.includes('staged-repeat/image') && i.complete && i.naturalWidth>0})()")
    if child.evaluate("data.progress.status === 'complete'"):
        assert frame.locator('#paired tbody tr').count()==3
        assert '未达到预设门槛' in frame.locator('#conclusion').inner_text()
    assert '当前实验 · DropPath 2×2' in page.locator('#ocr-bridge-toolbar').inner_text()
    page.screenshot(path=str(DEST/'swanlab-base-curriculum.png'),full_page=True)
    frame.locator('#attributionDetails > summary').click()
    assert frame.locator('#attributionPairs tbody tr').count()==4
    assert frame.locator('#attributionTeachers tbody tr').count()==2
    child.wait_for_function("(()=>{const i=document.querySelector('#attributionPanel img');return i.complete && i.naturalWidth>0})()")
    frame.locator('#attributionFinding').scroll_into_view_if_needed()
    page.screenshot(path=str(DEST/'swanlab-error-attribution.png'),full_page=True)
    assert not errors,errors
    result=dict(status='passed',swanlab_embed=True,separate_dev_and_estr=True,final_metric_bars=True,real_estr_error_images=True,error_attribution_visible=True,browser_errors=errors)
    (DEST/'browser-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False));browser.close()
