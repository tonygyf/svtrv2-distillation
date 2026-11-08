from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle');frame=page.frame_locator('#ocr-native-research iframe')
    frame.get_by_text('S1：顺序是否重要，还是质量组成在起作用？',exact=True).wait_for()
    frame.locator('#results tbody tr').first.wait_for();assert frame.locator('#jobs tbody tr').count()==3;assert frame.locator('#results tbody tr').count()>=4
    frame.locator('#kind').select_option('best');frame.locator('#kind').select_option('last')
    frame.locator('#control').select_option('Domain-L');frame.locator('#errors tbody tr').first.wait_for()
    im=frame.locator('#errors img').first;im.scroll_into_view_if_needed();im.evaluate('(im)=>im.decode()')
    frame.locator('h1').scroll_into_view_if_needed();page.screenshot(path='/home/gyf/experiment_hub/reports/research-dashboard/order-controls.png',full_page=True)
    assert not errors,errors;browser.close()
print('PASS: order-control page, two-GPU queue, reused LR control, Last/Best and development LR images')
