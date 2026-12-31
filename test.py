from pathlib import Path
import json,pandas as pd
r=Path(__file__).resolve().parent
q=r/'precipitation_source.csv'
rain=pd.read_csv(q,skiprows=next(i+1 for i,l in enumerate(q.read_text().splitlines()) if l.strip()=='-END HEADER-'))
from playwright.sync_api import sync_playwright
rep=json.loads((r/'report.json').read_text())
tests={}
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
 page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
 errs=[];page.on('pageerror',lambda e:errs.append(str(e)))
 page.set_content((r/'InfraResWM.html').read_text())
 for k,c in rep['cohorts'].items():
  page.select_option('#cohort',k)
  vals=page.evaluate('run()')
  diff=max(abs(a-b) for a,b in zip(vals,c['forecast']))
  tests['forecast_'+k]={'max_abs_diff':diff,'pass':diff<.1}
 page.select_option('#cohort','all')
 page.screenshot(path=str(r/'dashboard.png'))
 with page.expect_download() as dl: page.click('#export')
 tests['csv_export']=dl.value.suggested_filename=='infrareswm_aggregate.csv'
 # valid historical data fixture identical to uploaded data, then modified values validate forecast sensitivity
 raw=q.read_text()
 page.route('https://power.larc.nasa.gov/**',lambda route:route.fulfill(status=200,content_type='text/plain',headers={'Access-Control-Allow-Origin':'*'},body=raw))
 base=page.evaluate('run()')
 page.click('#rain');page.wait_for_function("document.querySelector('#api').textContent.startsWith('Received and applied')")
 updated=page.evaluate('run()')
 tests['historical_precipitation_api_fixture']={'pass':max(abs(a-b) for a,b in zip(base,updated))<.1,'before':base,'after':updated}
 # test modified annual data to exercise input connection; not a real observation
 mod=rain.copy();mod.loc[mod.YEAR.isin([2014,2015]),'ANN']+=.3
 changed=mod.to_csv(index=False)
 page.unroute('https://power.larc.nasa.gov/**')
 page.route('https://power.larc.nasa.gov/**',lambda route:route.fulfill(status=200,content_type='text/plain',headers={'Access-Control-Allow-Origin':'*'},body=changed))
 page.click('#rain');page.wait_for_function("document.querySelector('#api').textContent.startsWith('Received and applied')")
 alt=page.evaluate('run()')
 tests['weather_input_affects_model']={'pass':max(abs(a-b) for a,b in zip(base,alt))>.01,'max_diff':max(abs(a-b) for a,b in zip(base,alt))}
 page.click('#resetWeather')
 tests['reset']=max(abs(a-b) for a,b in zip(base,page.evaluate('run()')))<.001
 page.unroute('https://power.larc.nasa.gov/**')
 page.route('https://power.larc.nasa.gov/**',lambda route:route.fulfill(status=200,content_type='text/plain',headers={'Access-Control-Allow-Origin':'*'},body='PARAMETER,YEAR,LAT,LON,ANN\nPRECTOTCORR,2014,35,138.125,1'))
 page.click('#rain');page.wait_for_function("document.querySelector('#api').textContent.startsWith('Live request unavailable')")
 tests['reject_incomplete_grid']=True
 page.unroute('https://power.larc.nasa.gov/**')
 page.route('https://power.larc.nasa.gov/**',lambda route:route.abort())
 page.click('#rain');page.wait_for_function("document.querySelector('#api').textContent.startsWith('Live request unavailable')")
 tests['network_failure']=True
 page.unroute('https://power.larc.nasa.gov/**')
 temp=(r/'temperature_source.csv').read_text()
 page.route('https://power.larc.nasa.gov/**',lambda route:route.fulfill(status=200,content_type='text/plain',headers={'Access-Control-Allow-Origin':'*'},body=temp))
 page.click('#fetch');page.wait_for_function("document.querySelector('#api').textContent.startsWith('Received and applied')")
 tests['historical_temperature_api_fixture']=max(abs(a-b) for a,b in zip(base,page.evaluate('run()')))<.1
 page.click('#resetWeather')
 page.route('https://www.fema.gov/**',lambda route:route.fulfill(status=200,content_type='application/json',headers={'Access-Control-Allow-Origin':'*'},body='{"metadata":{"count":123}}'))
 page.click('#fema');page.wait_for_function("document.querySelector('#api').textContent.includes('123')")
 tests['fema_fixture']=True
 page.route('https://gibs.earthdata.nasa.gov/**',lambda route:route.fulfill(status=200,content_type='application/xml',headers={'Access-Control-Allow-Origin':'*'},body='<WMS_Capabilities><Layer/></WMS_Capabilities>'))
 page.click('#gibs');page.wait_for_function("document.querySelector('#api').textContent.startsWith('WMS capabilities received')")
 tests['gibs_fixture']=True
 page.click('#vision')
 tests['spectral_audit']=page.locator('#visionstatus').inner_text()
 tests['javascript_errors']=errs
 b.close()
print(json.dumps(tests,indent=2))
(r/'smoke_tests.json').write_text(json.dumps(tests,indent=2))