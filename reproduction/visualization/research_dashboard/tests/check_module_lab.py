"""Browser smoke for module illustrations and the real SwanLab entry."""
from playwright.sync_api import sync_playwright
import json
BASE='http://100.88.81.10:5094'
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1360,'height':1000})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(BASE+'/research/static/fused_necks_current.html',wait_until='networkidle')
    root=page.locator('#ocr-module-lab')
    root.locator('[data-reset]').click()
    ids=root.locator('[data-module]').evaluate_all('(xs)=>xs.map(x=>x.dataset.module)')
    assert len(ids)==10
    for id in ids:
        root.locator(f'[data-module="{id}"]').click()
        assert root.get_attribute('data-module')==id
        for i in range(4):
            assert root.get_attribute('data-step')==str(i)
            assert len(root.locator('[data-caption]').inner_text())>10
            for c in root.locator('canvas').all():
                assert c.evaluate('(c)=>c.getContext("2d").getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===3&&v>0)')
            root.locator('[data-next]').click()
    root.locator('[data-module=safm]').click()
    root.locator('[data-play]').click();page.wait_for_timeout(2200)
    assert root.get_attribute('data-step')!='0'
    root.locator('[data-play]').click()
    frozen=root.get_attribute('data-step');page.wait_for_timeout(2100)
    assert root.get_attribute('data-step')==frozen
    for theme in ['light','dark']:
        page.emulate_media(color_scheme=theme);page.wait_for_timeout(300)
        page.set_viewport_size({'width':1360,'height':1000})
        for id in ['safm','lsk','ctc','reverse']:
            root.locator(f'[data-module={id}]').click()
            for _ in range(3): root.locator('[data-next]').click()
            root.screenshot(path=f'/tmp/ocr-lab-{theme}-{id}.png')
        page.set_viewport_size({'width':360,'height':900});page.wait_for_timeout(300)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        root.screenshot(path=f'/tmp/ocr-lab-{theme}-mobile.png')
    page.goto(BASE+'/projects/svtr',wait_until='networkidle')
    page.frame_locator('#swan-hub-panel iframe').locator('#ocr-module-lab').wait_for(timeout=15000)
    assert not errors,errors
    print(json.dumps({'modules':ids,'controls':'passed','desktop_mobile_theme':'passed','swanlab_entry':'passed','js_errors':errors},ensure_ascii=False))
    browser.close()
