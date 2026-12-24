import numpy as np
rng=np.random.default_rng(1)
def dets(T,tb,model):
    t=np.arange(T,dtype=float); D=[np.ones(T),t/T]
    if tb is not None:
        if model in 'AC': D.append((t>tb)*1.)
        if model in 'BC': D.append((t>tb)*(t-tb)/T)
    return np.column_stack(D)
def lam2(x,k,p,tb,model):
    L=len(x); X=np.column_stack([x[k:],x[:-k]]); off=k
    dX=np.diff(X,axis=0); n=len(X)
    rows=np.arange(p+1,n); Z0=dX[rows-1]; Z1=X[rows-1]
    Z2=[dX[rows-1-i] for i in range(1,p+1)]
    d=dets(L,tb,model)[rows+k]
    Z2=np.column_stack(Z2+[d])
    Q=np.linalg.qr(Z2)[0]; R0=Z0-Q@(Q.T@Z0); R1=Z1-Q@(Q.T@Z1)
    s=np.linalg.svd(np.linalg.qr(R0)[0].T@np.linalg.qr(R1)[0],compute_uv=False)
    return -len(rows)*np.log1p(-s[1]**2),len(rows),rows+k
def adf(x,q,tb,model,rows):
    dx=np.diff(x); X=np.column_stack([x[rows-1]]+[dx[rows-1-i] for i in range(1,q+1)]+[dets(len(x),tb,model)[rows]])
    y=dx[rows-1]; b,rs,rk,_=np.linalg.lstsq(X,y,rcond=None); r=y-X@b; nu=len(y)-X.shape[1]
    return b[0]/np.sqrt(r@r/nu*np.linalg.inv(X.T@X)[0,0]),nu
for k in (2,3,4):
  for m in 'ABC':
    w=0
    for _ in range(20):
        x=np.cumsum(rng.standard_normal(200)); tb=int(rng.integers(40,160)); p=k-1
        lr,n,rows=lam2(x,k,p,tb,m); t,nu=adf(x,2*k-1,tb,m,rows)
        w=max(w,abs(lr-n*np.log1p(t*t/nu)))
    print('identity p=k-1',k,m,'max abs err',w)
for T in (200,800,3200):
    d=[]
    for _ in range(60):
        x=np.cumsum(rng.standard_normal(T)); g=range(int(.15*T),int(.85*T),max(1,T//40)); a=[];b=[]
        for tb in g:
            lr,n,rows=lam2(x,3,1,tb,'C'); a.append(lr); t,_=adf(x,4,tb,'C',rows); b.append(t*t)
        d.append(max(abs(np.array(a)-np.array(b))))
    print('k=3,p=1 T',T,'median sup_tb |LR-t^2|',np.median(d))
