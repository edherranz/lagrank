import numpy as np
g=np.random.default_rng(int(__import__('sys').argv[1])); X=[];names=[]
def add(n,x): names.append(n); X.append(np.asarray(x,float))
T=120; t=np.arange(120.); rw=lambda:g.standard_normal(T).cumsum()
bases={'rw':rw(),'ramp':np.maximum(0,t-45),'quad':t**2,'cubic':t**3,'cos1':np.cos(.3*t),'cos2':np.cos(.3*t)+np.cos(.7*t),'alt':np.cumsum((-1)**t),'alt01':t%2,
 'per3':np.cumsum(np.tile([1.,0,-1],40)),'step':(t>60)*1.,'steps':np.floor(t/20),'exp1.05':1.05**t,'exp1.3':1.3**t,'geo.5':.5**t,'line':t,'const':np.ones(T),'spike':(t==50)*1.,'lastjump':(t==119)*1.,
 'firstjump':(t>0)*1.,'half0':np.r_[np.zeros(60),rw()[:60]],'halfline':np.r_[t[:60],60+rw()[:60]],'kink2':np.maximum(0,t-40)-2*np.maximum(0,t-80),'stepkink':5*(t>=50)+np.maximum(0,t-50)}
for k,b in bases.items():
    add(k,b)
    s=np.std(np.diff(b)) or 1
    for e in (1e-13,1e-10,1e-7,1e-4): add(f'{k}+{e:g}',b+e*s*rw())
for k in ('quad','ramp','alt','per3','cos2','line'):
    y=bases[k].copy(); y[-1]+=50; add(k+'_end',y); y=bases[k].copy(); y[60:]+=7; add(k+'_mid',y)
for c in (1e3,1e6,1e9): add(f'rw+{c:g}t',bases['rw']+c*t); add(f'rw+{c:g}',bases['rw']+c)
for i in range(8): add(f'disc{i}',np.cumsum(g.choice([-1.,0,1],T,p=[.04*(i+1)/2,1-.04*(i+1),.04*(i+1)/2])))
for r in (1.02,1.1,1.2,1.4):
    x=np.zeros(T)
    for i in range(1,T): x[i]=r*x[i-1]+g.standard_normal()
    add(f'ar{r}',x)
for i in range(4): add(f'round{i}',np.round(rw(),i))
np.savetxt('work/X.csv',np.array(X).T,delimiter=',',fmt='%.17g'); open('work/names','w').write('\n'.join(names))
np.savetxt('work/S.csv',g.choice([-1,1],(39,T-1)),delimiter=',',fmt='%d'); np.savetxt('work/w.csv',rw(),fmt='%.17g')
