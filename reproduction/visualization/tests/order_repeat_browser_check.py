from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_role('link',name='上一轮三种子复核').click()
    frame.get_by_text('质量顺序与多质量辅助 · 三种子复核',exact=True).wait_for()
    frame.locator('#summary tbody tr').first.wait_for();assert frame.locator('#jobs tbody tr').count()==4
    assert frame.locator('#summary tbody tr').count()==6 and frame.locator('#paired tbody tr').count()>=1
    frame.locator('#kind').select_option('best')
    actual=page.locator('#ocr-native-research iframe').element_handle().content_frame()
    actual.wait_for_function("echarts.getInstanceByDom(document.getElementById('words')).getOption().title[0].text.includes('best')")
    frame.locator('#kind').select_option('last')
    frame.locator('#comparison').select_option('Order-Mixed/Domain-L')
    actual.wait_for_function("document.querySelectorAll('#paired tbody tr').length===1")
    frame.locator('#errors tbody tr').first.wait_for()
    image=frame.locator('#errors img').first;image.scroll_into_view_if_needed();image.evaluate('(img)=>img.decode()')
    frame.locator('#errorSeed').select_option('43')
    frame.get_by_text('所选训练尚未完成；双LR只存在seed42',exact=True).wait_for()
    frame.locator('#errorSeed').select_option('42')
    frame.locator('#comparison').select_option('Order-Reverse/StageAux-S1')
    frame.locator('summary').click();frame.locator('#loss canvas').first.wait_for()
    assert actual.evaluate("echarts.getInstanceByDom(document.getElementById('words')).getOption().series[0].type")=='bar'
    frame.get_by_role('link',name='上一轮seed42顺序对照').click()
    frame.get_by_text('S1：顺序是否重要，还是质量组成在起作用？',exact=True).wait_for()
    page.reload(wait_until='networkidle')
    page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/order-repeat.png',full_page=True)
    assert not errors,errors;browser.close()
print('PASS: current SwanLab page, bars,4-job queue,Last/Best,paired seeds,error images,single-seed gap and previous-page archive')
