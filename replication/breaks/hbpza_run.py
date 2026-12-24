import subprocess,numpy as np
from multiprocessing.pool import ThreadPool
def f(a):
    T,R,ph,l,s,lam,i=a
    x=np.fromstring(subprocess.run(list(map(str,['./h',T,R,ph,l,s,lam,i,1])),capture_output=True,text=True).stdout,sep=' ').reshape(-1,2)
    c=np.array([-4.45,-4.49,-4.55])[np.minimum(x[:,1].astype(int),2)]; k=x[:,1]
    return a,(x[:,0]<c).mean(),[(k==j).mean().round(2) for j in (0,1,2)]
J=[]
for T,R in((200,4000),(1000,1500)):
    for d in((1,0,0),(1,0,.2),(1,0,1),(1,0,3),(1,10,0),(1,20,-20),(.9,0,0),(.9,0,1),(.9,0,3),(.9,10,0),(.9,20,-20),(.8,0,1),(.8,0,3),(.8,10,0)): J.append((T,R,*d,.5,len(J)+200))
for T,R in((100,2000),(500,1000)):
    for lam in(.25,.5):
        for ph in(1,.9,.7,.5,.25,0): J.append((T,R,ph,950,2,lam,len(J)+200))
J.append((200,4000,.9,0,.2,.5,len(J)+200))
print("HBPZA rebuilt, paper's critical values. T reps phi level slope lambda | REJECTION rate | share with 0,1,2 breaks found")
for a,r,k in ThreadPool(2).imap(f,J): print(*a[:-1],'|',f'{r:.3f}','|',*k,flush=True)
