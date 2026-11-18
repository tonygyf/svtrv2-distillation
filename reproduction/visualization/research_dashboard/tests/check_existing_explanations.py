"""All existing experiment pages keep their grouping and receive a light explainer."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
BASE='http://100.88.81.10:5094'
static=Path('/home/gyf/experiment_hub/research_dashboard/static')
pages=[p.name for p in static.glob('*.html') if '</body>' in p.read_text() and p.name!='module_replacement.html']
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    context=browser.new_context(color_scheme='dark',viewport={'width':1240,'height':950})
    results=[]
    for file in pages:
        page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(BASE+'/research/static/'+file,wait_until='domcontentloaded')
        box=page.locator('#experiment-explanation');box.wait_for(state='attached')
        if file=='fused_necks_current.html':box.locator('..').locator('summary').click()
        box.locator('[data-act=reset]').click()
        assert page.evaluate('getComputedStyle(document.documentElement).colorScheme')=='light',file
        assert box.locator('canvas').count()==3,file
        options=box.locator('option').evaluate_all('(xs)=>xs.map(x=>x.value)')
        for option in options:
            if len(options)>1:box.locator('select').select_option(option)
            for _ in range(3):box.locator('[data-act=next]').click()
            assert box.get_attribute('data-step')=='3',file
            box.locator('[data-act=reset]').click()
        if file in ['order_repeat.html','length_intervention.html','fused_necks_current.html']:
            page.screenshot(path='/tmp/explain-'+file+'.png',full_page=False)
        assert not errors,(file,errors)
        results.append({'page':file,'groups':len(options),'theme':'light under dark browser'})
        page.close()
    page=context.new_page();page.goto(BASE+'/cppd',wait_until='domcontentloaded')
    box=page.locator('#experiment-explanation');box.wait_for()
    for value,key in [('blur','cppdBlur'),('paired','cppdPaired'),('character','cppdCharacter'),('bridge','cppdBridge')]:
        page.locator('#phase').select_option(value)
        assert box.get_attribute('data-group')==key
    page.set_viewport_size({'width':360,'height':900})
    box.locator('[data-act=reset]').click()
    for _ in range(3):box.locator('[data-act=next]').click()
    assert box.evaluate('(e)=>e.scrollWidth<=e.clientWidth+1')
    box.screenshot(path='/tmp/explain-cppd-mobile.png')
    results.append({'page':'CPPD existing phase selector','groups':4})
    page=context.new_page();page.goto(BASE+'/charts?project=svtr&direction=replacement',wait_until='domcontentloaded')
    frame=page.frame_locator('#swan-hub-panel iframe')
    frame.locator('#audit-filter').wait_for()
    frame.locator('#audit-filter').select_option('unit')
    assert frame.locator('#audit-rows tr').count()==48
    frame.locator('[data-action=reset]').click()
    for _ in range(3):frame.locator('[data-action=next]').click()
    assert frame.locator('#step-count').inner_text()=='4 / 4'
    page.locator('#swan-hub-overview').click()
    frame.locator('#ocr-module-lab').wait_for()
    assert frame.locator('#module-audit').count()==0
    results.append({'page':'Separate module replacement toolbar route','unit_entries':48})
    print(json.dumps(results,ensure_ascii=False))
    browser.close()
