"""Regression: two stage entries, compact archive, readable Proof and native SwanLab."""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard')
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1600,'height':1100});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    page.wait_for_selector('#ocr-native-research iframe')
    frame=page.locator('#ocr-native-research iframe').content_frame
    frame.locator('#alJobs tbody tr').first.wait_for()
    assert frame.locator('#alJobs tbody tr').count()==18
    frame.locator('details').last.locator('summary').click()
    frame.get_by_text('九组GR历史探索',exact=True).click()
    frame.locator('#grJobs tbody tr').first.wait_for()
    assert frame.locator('#grJobs tbody tr').count()==9
    frame.get_by_text('APCRD归因结果',exact=True).click()
    frame.locator('#apTable tbody tr').first.wait_for()
    assert frame.locator('#apTable tbody tr').count()==5
    assert frame.locator('#apPairs tbody tr').count()==6
    assert frame.locator('#apJobs tbody tr').count()==15
    assert page.frames[1].evaluate("charts.apCer.getOption().series[0].type==='bar'")
    assert 'APCRD' in frame.locator('#status').inner_text()
    assert page.locator('#ocr-bridge-toolbar > button').count()==2
    assert frame.locator('nav').count()==0
    page.screenshot(path=str(OUT/'swanlab-APCRD.png'),full_page=True)
    frame.locator('#apMonitor > summary').click()
    assert frame.locator('#apEpochs tbody tr').count()==30
    assert page.frames[1].evaluate("charts.apCoef.getOption().series[0].data.length===30")
    frame.locator('#apGrad').scroll_into_view_if_needed()
    page.screenshot(path=str(OUT/'swanlab-APCRD-gradients.png'),full_page=True)
    page.locator('#ocr-proof-tab').click()
    frame.locator('#archiveTable tbody tr').first.wait_for()
    assert frame.locator('#archiveTable tbody tr').count()==3
    assert frame.locator('#pairedTable tbody tr').count()==3
    assert '未达到预设门槛' in frame.locator('#archiveFinding').inner_text()
    assert page.frames[1].evaluate("charts.archiveCer.getOption().series[0].type==='bar'")
    page.screenshot(path=str(OUT/'swanlab-compact-archive.png'),full_page=True)
    frame.locator('#previousC > summary').click()
    assert frame.locator('#e6Table tbody tr').count()==3
    frame.locator('#stageResults > summary').click()
    assert frame.locator('#stageTable tbody tr').count()==5
    assert frame.locator('#stageJobs tbody tr').count()==15
    assert page.frames[1].evaluate("charts.stageCer.getOption().series[0].type==='bar'")
    frame.locator('#previousC > summary').click()
    frame.locator('details').last.locator('summary').click()
    link=frame.locator('#proofLinks a').first
    with page.expect_popup() as opened:link.click()
    proof=opened.value;proof.wait_for_load_state('networkidle')
    proof.locator('#results tbody button').first.wait_for()
    assert 'proof=' in proof.url and 'Proof' in proof.locator('h1').inner_text()
    proof.close()
    page.locator('#ocr-bridge-toolbar details summary').click()
    page.locator('#ocr-original-tab').click();page.wait_for_timeout(500)
    assert page.locator('.chart-container').first.is_visible()
    page.locator('#ocr-enhanced-tab').click()
    frame.locator('#alJobs tbody tr').first.wait_for()
    assert not errors,errors
    browser.close()
print('PASS: two stage entries, APCRD gradients, archived C/E6, one-page archive, frozen Proof and native SwanLab')
