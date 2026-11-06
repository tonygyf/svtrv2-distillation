from pathlib import Path
from playwright.sync_api import sync_playwright
OUT=Path('/home/gyf/experiment_hub/reports/research-dashboard')
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto('http://100.88.81.10:5094/charts',wait_until='networkidle')
 page.wait_for_selector('#ocr-native-research iframe')
 frame=page.locator('#ocr-native-research iframe').content_frame
 frame.locator('#n').wait_for();page.wait_for_timeout(1500)
 focused=page.frames[1].evaluate("({count:document.querySelector('#n').textContent,bars:charts.accuracyChart.getOption().series[0].type,labels:charts.accuracyChart.getOption().xAxis[0].data})")
 assert focused['count']=='3' and focused['bars']=='bar',focused
 assert len(focused['labels'])==3
 page.screenshot(path=str(OUT/'swanlab-focused-research.png'),full_page=True)
 frame.locator('#fdTab').click();page.wait_for_timeout(650)
 assert frame.locator('#fdAudit').inner_text()=='完全一致'
 assert frame.locator('#fdTable tbody tr').count()==3
 assert frame.locator('#fdJobs tbody tr').count()==15
 assert frame.locator('#fdExisting tbody tr').count()==6
 five=page.frames[1].evaluate("({accuracy:charts.fdAccuracy.getOption().series[0].type,cer:charts.fdCer.getOption().series[0].type,paired:charts.fdPairedChart.getOption().series[0].type,loss:charts.fdLoss.getOption().series.map(r=>r.type)})")
 assert five=={'accuracy':'bar','cer':'bar','paired':'scatter','loss':['line']*3},five
 if frame.locator('#fdCount').inner_text()=='15/15':
  assert frame.locator('#fdSeeds tbody tr').count()==15
  assert frame.locator('#fdIntervals tbody tr').count()==3
 page.screenshot(path=str(OUT/'swanlab-fd-five.png'),full_page=True)
 frame.locator('#tagTab').click();page.wait_for_timeout(600)
 assert frame.locator('#tagAudit').inner_text()=='完全一致'
 assert frame.locator('#tagTable tbody tr').count() in [3,4]
 if '已完成' in frame.locator('#tagStatus').inner_text():
  assert frame.locator('#tagTable tbody tr').count()==4
  assert frame.locator('#tagGateTable tbody tr').count()==30
 tagged=page.frames[1].evaluate("({accuracy:charts.tagAccuracy.getOption().series[0].type,cer:charts.tagCer.getOption().series[0].type,loss:charts.tagLoss.getOption().series.map(r=>r.type),gate:charts.tagGate.getOption().series.map(r=>r.type)})")
 assert tagged=={'accuracy':'bar','cer':'bar','loss':['line']*3,'gate':['line']*4},tagged
 page.screenshot(path=str(OUT/'swanlab-tag-development.png'),full_page=True)
 frame.locator('#dlrgTab').click();page.wait_for_timeout(600)
 assert frame.locator('#dlrgAudit').inner_text()=='已通过'
 assert frame.locator('#dlrgTable tbody tr').count() in [3,4]
 dlrg=page.frames[1].evaluate("({accuracy:charts.dlrgAccuracy.getOption().series[0].type,cer:charts.dlrgCer.getOption().series[0].type,loss:charts.dlrgLoss.getOption().series.map(r=>r.type),validation:charts.dlrgValidation.getOption().series.map(r=>r.type)})")
 assert dlrg=={'accuracy':'bar','cer':'bar','loss':['line']*3,'validation':['line']*2},dlrg
 page.screenshot(path=str(OUT/'swanlab-dlrg-development.png'),full_page=True)
 frame.locator('#pilotTab').click();page.wait_for_timeout(700)
 assert frame.locator('#repeatTable tbody tr').count()==4
 repeated=page.frames[1].evaluate("({accuracy:charts.repeatAccuracy.getOption().series[0].type,cer:charts.repeatCer.getOption().series[0].type})")
 assert repeated=={'accuracy':'bar','cer':'bar'},repeated
 assert frame.locator('#repeatSeeds tbody tr').count()==12
 assert frame.locator('#repeatSamples tbody tr').count()==4
 for kind in ['best','last5','last']:
  frame.locator('#repeatKind').select_option(kind);page.wait_for_timeout(250)
  assert frame.locator('#repeatTable tbody tr').count()==4
 page.screenshot(path=str(OUT/'swanlab-e3-three-seed.png'),full_page=True)
 frame.locator('#pilotArchive').click();page.wait_for_timeout(500)
 assert frame.locator('#pilotTable tbody tr').count()==4
 pilot=page.frames[1].evaluate("({accuracy:charts.pilotAccuracy.getOption().series[0].type,cer:charts.pilotCer.getOption().series[0].type,trend:charts.pilotTrend.getOption().series.length})")
 assert pilot=={'accuracy':'bar','cer':'bar','trend':4},pilot
 assert frame.locator('#pilotDiagnostics tbody tr').count()==2
 assert '3224143' in frame.locator('#pilotSource').inner_text()
 page.screenshot(path=str(OUT/'swanlab-e3-development-pilot.png'),full_page=True)
 frame.locator('#mainTab').click();page.wait_for_timeout(200)
 frame.locator('#dataset').select_option('Common（6集均值）');page.wait_for_timeout(500)
 assert frame.locator('#n').inner_text()=='3'
 frame.locator('#dataset').select_option('TextZoom/全部（按图加权）');page.wait_for_timeout(500)
 frame.locator('[data-tab="analysisView"]').click();page.wait_for_timeout(800)
 assert frame.locator('#teacherAuc').inner_text()=='0.936'
 assert frame.locator('#ordinaryVerdict').inner_text()=='支持'
 assert frame.locator('#incrementVerdict').inner_text()=='证据不足'
 assert frame.locator('#reliabilityAssociations tbody tr').count()==3
 assert frame.locator('#reliabilityQuadrants tbody tr').count()==2
 assert '29.000' in frame.locator('#reliabilityDeletionFinding').inner_text()
 analytical=page.frames[1].evaluate("({bins:charts.reliabilityBinsChart.getOption().series[0].type,interval:charts.reliabilityIntervalChart.getOption().series[0].type,edits:charts.reliabilityEditChart.getOption().series[0].type,confusion:charts.reliabilityConfusion.getOption().series[0].type})")
 assert analytical=={'bins':'bar','interval':'scatter','edits':'bar','confusion':'heatmap'},analytical
 labels=page.frames[1].evaluate("({accuracy:charts.reliabilityBinsChart.getOption().series[0].label.formatter({value:14.8936}),edits:charts.reliabilityEditChart.getOption().series[0].label.formatter({value:-40.3333})})")
 assert labels=={'accuracy':'14.9%','edits':'-40.3'},labels
 page.frames[1].evaluate("charts.reliabilityBinsChart.dispatchAction({type:'showTip',seriesIndex:0,dataIndex:0})")
 page.screenshot(path=str(OUT/'swanlab-teacher-confidence-analysis.png'),full_page=True)
 frame.locator('#legacyObservations summary').first.click();page.wait_for_timeout(600)
 assert frame.locator('#transferTable tbody tr').count()==6
 assert frame.locator('#adaptedTable tbody tr').count()==2
 frame.locator('#cases img').first.wait_for()
 page.frames[1].wait_for_function("[...document.querySelectorAll('#cases img')].every(i=>i.complete&&i.naturalWidth>0)")
 page.screenshot(path=str(OUT/'swanlab-focused-transfer.png'),full_page=True)
 page.locator('#ocr-proof-tab').click();page.wait_for_timeout(1200)
 frame=page.locator('#ocr-native-research iframe').content_frame
 frame.locator('#results tbody button').first.wait_for();page.wait_for_timeout(800)
 assert 'proof=' in page.frames[1].url
 assert 'Proof' in page.frames[1].locator('h1').inner_text()
 page.screenshot(path=str(OUT/'swanlab-proof-archive.png'),full_page=True)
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
 page.wait_for_timeout(500)
 assert page.frames[1].url.split('?')[0].endswith('/focused')
 assert not errors,errors
 print('PASS: focused 3-control bars, transfer samples, frozen Proof and original SwanLab charts',focused,actual)
 browser.close()
