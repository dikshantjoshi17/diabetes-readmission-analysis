import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
r=np.random.default_rng(172)
n=3000
a=r.integers(20,91,n)
v=r.poisson(0.85,n)
d=1+r.binomial(13,.16+.025*np.minimum(v,5))
y=r.binomial(1,1/(1+np.exp(3.6-.63*v-.16*d-.011*(a-50))))
df=pd.DataFrame(dict(id=np.arange(n),age=a,prior=v,days=d,early=y))
df.to_csv('cohort.csv',index=False)
print(df.describe(),df.corr(),df.groupby(v.clip(max=2)).early.agg(['sum','size','mean']))
x=np.c_[a,v,d]
x=(x-x[:1800].mean(0))/x[:1800].std(0)
x=np.c_[np.ones(n),x]
b=np.zeros(4)
for i in range(30):
 p=1/(1+np.exp(-x[:1800]@b))
 h=x[:1800]
 b+=np.linalg.solve(h.T@(h*(p*(1-p))[:,None])+np.eye(4)*1e-8,h.T@(y[:1800]-p))
p=1/(1+np.exp(-x@b))
for start in (1800,2400):
 z=y[start:start+600]
 q=p[start:start+600]
 k=np.argsort(-q,kind='stable')[:90]
 print(start,z.sum(),z[k].sum(),(q[z==1,None]>q[z==0]).mean()+.5*(q[z==1,None]==q[z==0]).mean(),np.mean((q-z)**2),np.mean((y[:1800].mean()-z)**2),z[np.argsort(-v[start:start+600],kind='stable')[:90]].sum(),q.mean())
print('train',y[:1800].mean(),np.bincount(d),df.groupby(a>=65).early.agg(['size','sum']))
mask=np.zeros(600,bool)
mask[k]=True
for g in [a[2400:]<65,a[2400:]>=65]:
 print(g.sum(),z[g].sum(),mask[g].sum(),z[g&mask].sum())
print(df.duplicated().sum(),df.isna().sum())
