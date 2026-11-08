"""Verify the actual SwanLab embedded page, bars, curves and real error images."""
from pathlib import Path
import json,urllib.request
from playwright.sync_api import sync_playwright

DEST=Path('/home/gyf/experiment_hub/reports/research-dashboard/explore70');DEST.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1560,'height':1080})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.locator('h1').filter(has_text='Dev837').wait_for();frame.locator('#summary tbody tr').first.wait_for()
    assert page.locator('#ocr-enhanced-tab').inner_text()=='当前任务 · 质量辅助探索'
    child=next(f for f in page.frames if 'focused' in f.url)
    types=child.evaluate("Object.fromEntries(Object.entries(charts).map(([k,v])=>[k,v.getOption().series?.[0]?.type]))")
    assert types['words']==types['cer']=='bar',types
    frame.locator('#pair').select_option('End-HMH/StageAux-S1');frame.locator('#errors img').first.wait_for()
    child.wait_for_function("document.querySelector('#errors img').complete && document.querySelector('#errors img').naturalWidth>0")
    frame.locator('#curveBox summary').click();child.wait_for_function("charts.loss && charts.validation && charts.quality")
    assert child.evaluate("charts.loss.getOption().series[0].type")=='line'
    frame.locator('#scope').select_option('three');assert frame.locator('#summary tbody tr').count()>=5
    page.screenshot(path=str(DEST/'swanlab-explore70.png'),full_page=True)
    assert not errors,errors
    result=dict(status='passed',embedded_native_swanlab=True,final_metrics_bars=True,training_curves=True,real_LR_error_images=True,three_seed_scope=True,browser_errors=errors)
    (DEST/'browser-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
    browser.close()
