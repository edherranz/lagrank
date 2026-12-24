import numpy as np
rng=np.random.default_rng(3); T=200
def ssr(X,y): return np.linalg.lstsq(X,y,rcond=None)[1][0]
def stats(x):
    y=np.diff(x); z=x[:-1]; o=np.ones(T-1); s0=ssr(o[:,None],y); X=np.column_stack([o,z]); b=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@b
    t=b[1]/np.sqrt(r@r/(T-3)/((z-z.mean())**2).sum()); f=0
    for q in np.arange(.1,.46,.05):
        a,c=np.quantile(z,[q,1-q]); f=max(f,s0/ssr(np.column_stack([o,np.minimum(z-a,0),np.maximum(z-c,0)]),y))
    return t,f
def sim(ph,th,R):
    out=[]
    for _ in range(R):
        e=rng.standard_normal(T+50); x=np.zeros(T+50)
        for t in range(1,T+50):
            v=x[t-1]; x[t]=(v if abs(v)<=th else np.sign(v)*th+ph*(v-np.sign(v)*th))+e[t]
        out.append(stats(x[50:]))
    return np.array(out)
n=sim(1,1e9,4000); ct,cf=np.quantile(n[:,0],.05),np.quantile(n[:,1],.95)
print('T=200, unit root inside +-th, root ph outside; power at 5%: ADF, band sup test; se <=.013')
for ph,th in((.9,3),(.9,6),(.7,6),(.5,6),(.7,10),(.3,10)):
    a=sim(ph,th,1500); print(ph,th,(a[:,0]<ct).mean().round(3),(a[:,1]>cf).mean().round(3),flush=True)
