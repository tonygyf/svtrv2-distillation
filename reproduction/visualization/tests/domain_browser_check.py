"""Verify current research lives inside SwanLab with same-seed bar charts."""
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
    frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_text('HR/LR 双分支迁移：清晰监督是否有额外价值？',exact=True).wait_for(state='attached',timeout=20000)
    frame.locator('#results tbody tr').first.wait_for()
    assert frame.locator('#jobs tbody tr').count()>=8
    frame.locator('#seed').select_option('43');assert frame.locator('#results tbody tr').count()>=2
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    assert actual.evaluate("echarts.getInstanceByDom(document.getElementById('words')).getOption().series[0].type")=='bar'
    frame.locator('#seed').select_option('42')
    page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/domain-transfer.png',full_page=True)
    assert not errors,errors
    browser.close()
print('PASS: current domain-transfer page, same-seed selection, bar charts, and queue visible inside SwanLab')
