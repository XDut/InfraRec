import sys, pandas as pd, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
cols=['ISO_A3','NAM_1','year','ntl_mean','ntl_quality_prop_0_good']
j=pd.concat([c[c.ISO_A3.eq('JPN') & c.year.between(2012,2017) & c.NAM_1.isin(['Iwate','Miyagi','Hukusima'])] for c in pd.read_csv(sys.argv[1],usecols=cols,chunksize=100000)])
s=j.groupby('year').agg(ntl_mean=('ntl_mean','mean'),quality=('ntl_quality_prop_0_good','mean'),units=('ntl_mean','count'))
with open(sys.argv[2]) as file:
 n=next(i+1 for i,l in enumerate(file) if l.strip()=='-END HEADER-')
w=pd.read_csv(sys.argv[2],skiprows=n).replace(-999,np.nan)
assert set(w.PARAMETER)=={'T2M'}
with open(sys.argv[3]) as file:
 n=next(i+1 for i,l in enumerate(file) if l.strip()=='-END HEADER-')
rain=pd.read_csv(sys.argv[3],skiprows=n).replace(-999,np.nan)
assert set(rain.PARAMETER)=={'PRECTOTCORR'}
s.join(w.groupby('YEAR').ANN.mean().rename('temperature_c')).join(rain.groupby('YEAR').ANN.mean().rename('precip_mm_day')).loc[2012:2017].to_csv(R/'regional_context.csv')
