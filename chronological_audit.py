
"""Chronological, group-disjoint uncertainty audit for aggregate historical reconstruction."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import torch
from torch import nn
R=Path(__file__).resolve().parent
torch.set_num_threads(1)
obs=pd.read_csv(R/'observations.csv')
ctx=pd.read_csv(R/'regional_context.csv',index_col='year')
split=json.loads((R/'split.json').read_text())
rng=np.random.default_rng(921)
oldtrain=sorted(g for g,s in split.items() if s=='train')
cal=set(rng.choice(oldtrain,12,replace=False).tolist())
split={g:('calibration' if g in cal else s) for g,s in split.items()}
def cov(y):
 r=ctx.loc[y];return [np.log1p(r.ntl_mean),r.quality,r.temperature_c/20,r.precip_mm_day/5]
rows=[]
for (g,c),d in obs.groupby(['group','category']):
 d=d.set_index('fiscal_year').cumulative_completed.to_dict()
 cut=2015 if split[g]=='test' else 2013
 h=np.log1p([d[cut-1],d[cut]])
 rows.append((g,c,cut,[h[0]/10,h[1]/10,float(c=='land'),(cut-2012)/6,*cov(cut-1),*cov(cut)],np.log1p([d[cut+1],d[cut+2]])))
X=torch.tensor(np.array([r[3] for r in rows]),dtype=torch.float32)
Y=torch.tensor(np.array([r[4] for r in rows]),dtype=torch.float32)
ids={s:np.array([i for i,r in enumerate(rows) if split[r[0]]==s]) for s in ['train','validation','calibration','test']}
class Net(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.enc=nn.Linear(4 if mode=='ablation' else 12,12)
  self.dyn=nn.GRUCell(2,12) if mode=='gru' else nn.Linear(14,12)
  self.head=nn.Linear(12,1)
 def forward(self,x):
  z=torch.tanh(self.enc(x[:,:4] if self.mode=='ablation' else x));p=x[:,1:2]*10;out=[]
  for k in range(2):
   u=torch.cat([p/10,torch.full_like(p,(k+1)/2)],1)
   z=self.dyn(u,z) if self.mode=='gru' else torch.tanh(z+self.dyn(torch.cat([z,u],1)))
   p=p+nn.functional.softplus(self.head(z));out.append(p)
  return torch.cat(out,1)
def fit(mode,seed):
 torch.manual_seed(seed);m=Net(mode);opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.01)
 best=float('inf');state=None;at=0
 for e in range(300):
  opt.zero_grad();loss=nn.functional.smooth_l1_loss(m(X[ids['train']]),Y[ids['train']]);loss.backward();opt.step()
  with torch.no_grad(): v=float((m(X[ids['validation']])-Y[ids['validation']]).abs().mean())
  if v<best-1e-6:best=v;state={k:t.clone() for k,t in m.state_dict().items()};at=e
  if e-at>=45:break
 m.load_state_dict(state);torch.save(state,R/f'audit_{mode}_{seed}.pt')
 return m,at+1
fits=[fit('latent',k) for k in [10,11,12]]
gru,ge=fit('gru',10);abl,ae=fit('ablation',10)
with torch.no_grad():
 pred=torch.stack([m(X) for m,e in fits]).mean(0).numpy()
 y=Y.numpy();h=X.numpy()[:,:2]*10
 lin=np.log1p(np.maximum(0,np.expm1(h[:,1:2])+(np.expm1(h[:,1:2])-np.expm1(h[:,0:1]))*np.arange(1,3)))
 qs={'Latent ensemble':pred,'GRU':gru(X).numpy(),'No satellite/weather':abl(X).numpy(),'Linear counts':lin,'Persistence':np.repeat(h[:,1:2],2,axis=1)}
test=ids['test'];ci=ids['calibration']
groups=lambda ii: sorted(set(rows[i][0] for i in ii))
# group score = worst absolute log residual over series and horizons; independent groups not rows
scores=[float(np.max(np.abs(pred[j]-y[j]))) for g in groups(ci) for j in [[i for i in ci if rows[i][0]==g]]]
rank=math.ceil((len(scores)+1)*.9)
radius=float(sorted(scores)[rank-1]) if rank<=len(scores) else None
err=np.abs(pred-y)
lo=np.expm1(np.maximum(h[:,1:2],pred-radius));hi=np.expm1(pred+radius)
coverage=err<=radius
groupcov=[bool(np.all(coverage[[i for i in test if rows[i][0]==g]])) for g in groups(test)]
metrics={n:{'log_mae':float(np.abs(q[test]-y[test]).mean()),'count_mae':float(np.abs(np.expm1(q[test])-np.expm1(y[test])).mean())} for n,q in qs.items()}
# Paired bootstrap over test communities, descriptive interval only
tg=groups(test);delta=np.abs(pred-y)-np.abs(qs['No satellite/weather']-y)
bygroup=[delta[[i for i in test if rows[i][0]==g]].ravel() for g in tg]
draw=[]
for _ in range(3000):
 j=rng.integers(0,len(tg),len(tg));draw.append(np.concatenate([bygroup[k] for k in j]).mean())
report={'scope':'One disaster only; group-disjoint chronological audit. All model fitting, early stopping and calibration outcomes end FY2015, test forecasts end FY2017. Prior project development has already examined this test set, so not a fresh prospective validation. No future covariates. Group exchangeability across forecast origins is not established; nominal coverage is a diagnostic, not a guarantee.',
 'splits':{s:{'groups':len(groups(ii)),'series':len(ii),'origin':2015 if s=='test' else 2013} for s,ii in ids.items()},
 'metrics':metrics,'calibration':{'nominal':.9,'group_scores':len(scores),'rank':rank,'radius_log':radius,'test_point_coverage':float(coverage[test].mean()),'test_group_coverage':float(np.mean(groupcov)),'covered_test_groups':sum(groupcov),'test_groups':len(groupcov),'median_unit_width':float(np.median((hi-lo)[test]))},
 'paired_bootstrap':{'comparison':'latent minus no satellite/weather log absolute error','estimate':float(delta[test].mean()),'percentile_95':np.quantile(draw,[.025,.975]).tolist(),'replicates':len(draw)},
 'epochs':[e for m,e in fits]+[ge,ae]}
(R/'chronological_audit.json').write_text(json.dumps(report,indent=2))
(R/'audit_split.json').write_text(json.dumps(split,indent=2))
print(json.dumps(report,indent=2))
