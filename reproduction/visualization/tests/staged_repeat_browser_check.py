from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_text('Stage-wise 辅助迁移 · 三种子配对复核',exact=True).wait_for()
    frame.locator('#summary tbody tr').first.wait_for();assert frame.locator('#jobs tbody tr').count()==4
    assert frame.locator('#paired tbody tr').count()>=1
    frame.locator('#kind').select_option('best')
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    actual.wait_for_function("echarts.getInstanceByDom(document.getElementById('words')).getOption().title[0].text.includes('best')")
    frame.locator('#kind').select_option('last')
    frame.locator('#comparison').select_option('StageAux-S2/StageAux-S1')
    frame.locator('#errors tbody tr').first.wait_for()
    image=frame.locator('#errors img').first;image.wait_for();image.scroll_into_view_if_needed();image.evaluate('(img)=>img.decode()')
    frame.locator('#category').select_option('regressed');frame.locator('#errors tbody tr').first.wait_for()
    frame.locator('summary').click();frame.locator('#loss canvas').first.wait_for()
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    assert actual.evaluate("echarts.getInstanceByDom(document.getElementById('words')).getOption().series[0].type")=='bar'
    page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/staged-repeat.png',full_page=True)
    assert not errors,errors;browser.close()
print('PASS: three-seed page, four-job queue, Last/Best, paired deltas, LR error images and curves inside SwanLab')
