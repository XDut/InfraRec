"""Exploratory cross-disaster test of an auxiliary normalized growth model.
Not a validation of the original geospatial ensemble. Nepal is never used for fitting."""
from pathlib import Path
import json, math
from datetime import date
import numpy as np
import pandas as pd
import torch
from torch import nn
R=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(431)
o=pd.read_csv(R/'observations.csv')
split=json.loads((R/'split.json').read_text())
rows=[]
for (g,cat),d in o.groupby(['group','category']):
    if cat!='housing': continue
    v=d.set_index('fiscal_year').cumulative_completed.to_dict()
    for y in [2013,2014,2015]:
        a,b,c=[v[k] for k in [y-1,y,y+1]]
        if a<=0 or b<=0 or c<b or b<a: continue
        rows.append((split[g], y, math.log(b/a), math.log(c/b)))
train=[q for q in rows if q[0]=='train' and q[1]<=2014]
val=[q for q in rows if q[0]=='validation' and q[1]<=2014]
print('counts',len(train),len(val))
def xy(d):
    return torch.tensor([[q[2]] for q in d],dtype=torch.float32),torch.tensor([[q[3]] for q in d],dtype=torch.float32)
x,y=xy(train); vx,vy=xy(val)
m=nn.Sequential(nn.Linear(1,8),nn.Tanh(),nn.Linear(8,1),nn.Softplus())
opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.01)
best=float('inf'); state=None
for e in range(250):
    opt.zero_grad(); loss=nn.functional.smooth_l1_loss(m(x),y);loss.backward();opt.step()
    with torch.no_grad(): l=float((m(vx)-vy).abs().mean())
    if l<best: best=l;state={k:t.clone() for k,t in m.state_dict().items()}
m.load_state_dict(state);torch.save(state,R/'aux_growth.pt')
# Actual documented IDA counts; do not use programme target values or older assumption-based reporting.
obs=[('2020-10-06',209876),('2021-09-24',257207),('2022-12-31',313676)]
dt=lambda a,b:(date.fromisoformat(b)-date.fromisoformat(a)).days/365.2425
d1,d2=dt(obs[0][0],obs[1][0]),dt(obs[1][0],obs[2][0])
a,b,c=[v for _,v in obs]
g=math.log(b/a)/d1
with torch.no_grad(): rate=float(m(torch.tensor([[g]],dtype=torch.float32))[0,0])
pred={'Auxiliary neural growth':b*math.exp(rate*d2),'Persistence':b,'Linear annualized growth':b+(b-a)*d2/d1,'Constant log growth':b*math.exp(g*d2)}
res={'scope':'One external country-level aggregate observation, exploratory only; Japan public housing vs Nepal IDA household programme; irregular timestamps annualized; different scale, definitions and programme enrollment/verification changes. The original geospatial ensemble is not tested here. No Nepal data fitted, no satellite covariates used. Earlier assumed counts excluded.','training_windows':len(train),'validation_windows':len(val),'observations':obs,'input_years':d1,'forecast_years':d2,'forecast_rate':rate,'metrics':{k:{'predicted':v,'absolute_error':abs(v-c),'relative_error_percent':abs(v-c)/c*100} for k,v in pred.items()},'sources':['https://documents1.worldbank.org/curated/en/448981604237611786/pdf/Disclosable-Version-of-the-ISR-Earthquake-Housing-Reconstruction-Project-P155969-Sequence-No-11.pdf','https://documents1.worldbank.org/curated/en/269561636518091269/pdf/Disclosable-Version-of-the-ISR-Earthquake-Housing-Reconstruction-Project-P155969-Sequence-No-13.pdf','https://documents1.worldbank.org/curated/en/099050823052022936/pdf/P1559690634ae900f08b5d062bf08a958f6.pdf']}
(R/'external_test.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res,indent=2))
