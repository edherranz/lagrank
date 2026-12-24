import subprocess,numpy as np,sys
from multiprocessing.pool import ThreadPool
T=int(sys.argv[1]);R=int(sys.argv[2])
def run(d,i,fc,R=R): return np.fromstring(subprocess.run(['./r',str(T),str(R),*map(str,d),str(i),str(fc)],capture_output=True,text=True).stdout,sep=' ').reshape(-1,22)
n=run((1,0,0,.5),7,9); fc=np.quantile(n[:,21],.95); cv=np.quantile(n[:,:7],.05,axis=0)
D=[(1,0,0),(1,0,.2),(1,0,.5),(1,0,1),(1,0,3),(1,5,0),(1,10,0),(1,20,-20),(.9,0,0),(.9,0,.2),(.9,0,.5),(.9,0,1),(.9,0,3),(.9,5,0),(.9,10,0),(.9,20,-20)]
print('T',T,'reps',R,'cols: LSmin LS@diffdate LS@leveldate t@leveldate t@diffdate ZAimpulse LSA ; no-break cv | bootstrap | bootstrap with pretest')
for d,x in zip(D,ThreadPool(2).map(lambda a:run((*a[1],.5),a[0]+50,fc),enumerate(D))):
    f=lambda c:' '.join(f'{v:.3f}' for v in (x[:,:7]<c).mean(0))
    print(f'{str(d):13s}',f(cv),'|',f(np.quantile(x[:,7:14],.05,axis=0)),'|',f(np.quantile(x[:,14:21],.05,axis=0)),flush=True)
