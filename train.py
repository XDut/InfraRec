
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
R=Path(__file__).resolve().parent
torch.set_num_threads(1)
o=pd.read_csv(R/'observations.csv')
f=pd.read_csv(R/'regional_context.csv',index_col='year')
split=json.loads((R/'split.json').read_text())
# Fixed transforms, not fitted to held-out outcomes.
def context(year):
 a=f.loc[year]
 return [float(np.log1p(a.ntl_mean)),float(a.quality),float(a.temperature_c/20),float(a.precip_mm_day/5)]
rows=[]
for (group,cat),d in o.groupby(['group','category']):
 d=d.set_index('fiscal_year').sort_index()
 for cutoff in [2013,2014,2015]:
  # No final plan, no future satellite/weather values.
  h=[float(np.log1p(d.loc[y,'cumulative_completed'])) for y in [cutoff-1,cutoff]]
  x=[h[0]/10,h[1]/10,float(cat=='land'),(cutoff-2012)/6,*context(cutoff-1),*context(cutoff)]
  y=[float(np.log1p(d.loc[k,'cumulative_completed'])) for k in [cutoff+1,cutoff+2]]
  rows.append((group,cat,cutoff,x,y))
X=torch.tensor([a[3] for a in rows],dtype=torch.float32);Y=torch.tensor([a[4] for a in rows],dtype=torch.float32)
ids={k:torch.tensor([i for i,a in enumerate(rows) if split[a[0]]==k and (a[2]<=2014 if k in ['train','validation'] else a[2]==2015)]) for k in ['train','validation','test']}
class Net(nn.Module):
 def __init__(self,mode):
  super().__init__(); self.mode=mode; self.enc=nn.Linear(12 if mode!='ablation' else 4,12)
  self.dyn=nn.GRUCell(2,12) if mode=='gru' else nn.Linear(14,12)
  self.head=nn.Linear(12,1)
 def forward(self,x):
  z=torch.tanh(self.enc(x[:,:4] if self.mode=='ablation' else x))
  p=x[:,1:2]*10; out=[]
  for k in range(2):
   u=torch.cat([p/10,torch.full_like(p,(k+1)/2)],1)
   z=self.dyn(u,z) if self.mode=='gru' else torch.tanh(z+self.dyn(torch.cat([z,u],1)))
   p=p+torch.nn.functional.softplus(self.head(z));out.append(p)
  return torch.cat(out,1)
def fit(mode,seed):
 torch.manual_seed(seed);m=Net(mode);opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.01);best=float('inf');state=None;ep=0
 for e in range(300):
  opt.zero_grad();loss=nn.functional.smooth_l1_loss(m(X[ids['train']]),Y[ids['train']]);loss.backward();opt.step()
  with torch.no_grad(): v=(m(X[ids['validation']])-Y[ids['validation']]).abs().mean().item()
  if v<best-1e-6:best=v;state={k:t.detach().clone() for k,t in m.state_dict().items()};ep=e+1
  if e+1-ep>=45:break
 m.load_state_dict(state);torch.save(state,R/f'{mode}_{seed}.pt')
 return m,ep
models=[];epochs=[]
for k in [10,11,12]:
 m,e=fit('latent',k);models.append(m);epochs.append(e)
gru,ge=fit('gru',10)
abl,ae=fit('ablation',10)
with torch.no_grad():
 allp=torch.stack([m(X) for m in models]);p=allp.mean(0);g=gru(X);a=abl(X)
 persistence=(X[:,1:2]*10).expand(-1,2);lin=torch.log1p((torch.expm1(X[:,1:2]*10)+(torch.expm1(X[:,1:2]*10)-torch.expm1(X[:,0:1]*10))*torch.arange(1,3)).clamp_min(0))
 test=ids['test']; val=ids['validation']
 rad=float(torch.quantile((p[val]-Y[val]).abs().flatten(),.9))
 metrics={}
 for n,q in [('Latent ensemble',p),('GRU',g),('No satellite/weather',a),('Persistence',persistence),('Linear counts',lin)]:
  metrics[n]={'log_mae':float((q[test]-Y[test]).abs().mean()),'count_mae':float((torch.expm1(q[test])-torch.expm1(Y[test])).abs().mean()),'FY2017_log_mae':float((q[test,1]-Y[test,1]).abs().mean())}
 cohorts={}
 for cat in ['all','housing','land']:
  ii=[i for i in test.tolist() if cat=='all' or rows[i][1]==cat]
  if ii:
   cohorts[cat]={'inputs':X[ii].tolist(),'history':torch.expm1(X[ii,:2]*10).sum(0).tolist(),'actual':torch.expm1(Y[ii]).sum(0).tolist(),'forecast':torch.expm1(p[ii]).sum(0).tolist(),'gru':torch.expm1(g[ii]).sum(0).tolist(),'persistence':torch.expm1(persistence[ii]).sum(0).tolist(),'count':len(ii)}
 report={'source':'Japan Reconstruction Agency, 2018; World Bank Black Marble annual ADM2 statistics; NASA POWER monthly T2M and PRECTOTCORR','scope':'one historical disaster, pooled regional covariates; retrospective community split; FY2017 outcome year absent from training and validation; FY2016 overlaps training across different groups. No final plan denominator, no future covariates.','split':{k:{'windows':len(v),'groups':len(set(rows[i][0] for i in v.tolist()))} for k,v in ids.items()},'metrics':metrics,'epochs':epochs+[ge,ae],'validation_log_residual_p90':rad,'test_point_coverage':float(((p[test]-Y[test]).abs()<=rad).float().mean()),'weights':[{k:v.tolist() for k,v in m.state_dict().items()} for m in models],'cohorts':cohorts}
 (R/'report.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k not in ['weights','cohorts']},indent=2))
