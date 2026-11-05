from pathlib import Path
from playwright.sync_api import sync_playwright
OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard')
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
 page.wait_for_selector('#ocr-native-research iframe')
 frame=page.locator('#ocr-native-research iframe').content_frame
 frame.locator('#n').wait_for();page.wait_for_timeout(1500)
 actual=page.frames[1].evaluate("({bars:charts.accuracyChart.getOption().series[0].type,cer:charts.cerChart.getOption().series[0].type,count:document.querySelector('#n').textContent})")
 assert actual['bars']=='bar' and actual['cer']=='bar',actual
 assert int(actual['count'])>=3
 assert page.url=='http://100.88.81.10:5094/charts'
 page.screenshot(path=str(OUT/'swanlab-integrated-bars.png'),full_page=True)
 frame.locator('#results tbody button').first.click();page.wait_for_timeout(1000)
 assert frame.locator('#errorSamples img').count()>0
 page.frames[1].wait_for_function("[...document.querySelectorAll('#errorSamples img')].every(i=>i.complete&&i.naturalWidth>0)")
 page.screenshot(path=str(OUT/'swanlab-integrated-errors.png'),full_page=True)
 page.locator('#ocr-original-tab').click();page.wait_for_timeout(1000)
 assert page.locator('.chart-container').first.is_visible()
 page.screenshot(path=str(OUT/'swanlab-original-curves.png'),full_page=True)
 page.locator('#ocr-enhanced-tab').click();page.wait_for_timeout(400)
 assert page.locator('#ocr-native-research').is_visible()
 assert not errors,errors
 print('PASS: bars and error images embedded at 5094/charts; original SwanLab charts remain accessible',actual)
 browser.close()
