import subprocess,numpy as np
from multiprocessing.pool import ThreadPool
D=[(1,0,0),(1,0,.2),(1,0,1),(1,0,3),(1,10,0),(1,20,-20),(.9,0,0),(.9,0,1),(.9,0,3),(.9,10,0),(.9,20,-20),(.8,0,0),(.8,0,1),(.8,0,3),(.8,10,0),(0,20,-20),(.9,0,.2)]
for T,R in((100,4000),(200,4000),(1000,1000)):
    f=lambda a:np.fromstring(subprocess.run(['./l',str(T),str(R),*map(str,a[1]),str(a[0]+7),'.5'],capture_output=True,text=True).stdout,sep=' ').reshape(-1,2)
    r=ThreadPool(2).map(f,list(enumerate(D)))
    # critical values from 20000 separate samples, not from the no-break row itself
    h=np.fromstring(subprocess.run(['./l',str(T),str(20000 if T<1000 else 3000),'1','0','0','9001','.5'],capture_output=True,text=True).stdout,sep=' ').reshape(-1,2)
    cv=np.quantile(h,.05,axis=0); print(f"T={T} reps={R} held-out simulated no-break 5% critical values: A {cv[0]:.2f} C {cv[1]:.2f} (published A -3.566, C about -4.45 to -4.51)")
    print("phi level slope | model A | model C")
    for d,x in zip(D,r): print(d,(x<cv).mean(0).round(3))
