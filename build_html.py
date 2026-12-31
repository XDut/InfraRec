from pathlib import Path
import json,pandas as pd
R=Path(__file__).resolve().parent
t=(R/'template.html').read_text()
for key,name in [('__DATA__','report.json'),('__EXTERNAL__','external_test.json'),('__IMAGE__','image_sample.json'),('__AUDIT__','image_audit.json')]:
    t=t.replace(key,json.dumps(json.loads((R/name).read_text()),separators=(',',':')))
t=t.replace('__CONTEXT__',pd.read_csv(R/'regional_context.csv').to_json(orient='records'))
(R/'InfraResWM.html').write_text(t)
