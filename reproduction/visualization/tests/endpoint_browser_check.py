from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_text('反向课程：顺序与终点机制',exact=True).wait_for()
    frame.locator('#summary tbody tr').first.wait_for();assert frame.locator('#jobs tbody tr').count()==5
    assert frame.locator('#summary tbody tr').count()==4
    frame.locator('#scope').select_option('seed42');frame.locator('#kind').select_option('best')
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    actual.wait_for_function("echarts.getInstanceByDom(document.getElementById('words')).getOption().title[0].text.includes('best')")
    frame.locator('#kind').select_option('last');frame.locator('#comparison').select_option('Order-Reverse/Aligned-E1')
    frame.locator('#errors tbody tr').first.wait_for();image=frame.locator('#errors img').first;image.scroll_into_view_if_needed();image.evaluate('(img)=>img.decode()')
    frame.locator('#comparison').select_option('End-HMH/StageAux-S1');frame.locator('#errorSeed').select_option('43')
    frame.get_by_text('所选训练尚未完成；新增顺序只有seed42',exact=True).wait_for()
    frame.locator('#errorSeed').select_option('42');frame.locator('summary').click();frame.locator('#loss canvas').first.wait_for()
    assert actual.evaluate("echarts.getInstanceByDom(document.getElementById('words')).getOption().series[0].type")=='bar'
    frame.get_by_role('link',name='上一轮三种子复核').click();frame.get_by_text('质量顺序与多质量辅助 · 三种子复核',exact=True).wait_for()
    page.reload(wait_until='networkidle');page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/endpoint.png',full_page=True)
    assert not errors,errors;browser.close()
print('PASS: endpoint current page,5-job queue,seed scopes,Last/Best,bars,LR errors,curves and preserved history')
