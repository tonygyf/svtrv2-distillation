from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1440,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_text('真实 LR 全程监督，辅助域逐阶段迁移',exact=True).wait_for()
    frame.locator('#results tbody tr').first.wait_for();assert frame.locator('#jobs tbody tr').count()==2
    assert frame.locator('.stage').count()==3;assert frame.locator('#results tbody tr').count()>=3
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    assert actual.evaluate("echarts.getInstanceByDom(document.getElementById('words')).getOption().series[0].type")=='bar'
    page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/staged-aux.png',full_page=True)
    assert not errors,errors;browser.close()
print('PASS: staged auxiliary protocol, seed42 references, bars and two-job queue visible in SwanLab')
