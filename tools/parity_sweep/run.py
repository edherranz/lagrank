import sys,warnings,numpy as np; sys.path.insert(0,'../../python/src'); warnings.simplefilter('ignore'); import lagrank as L
X=np.loadtxt('work/X.csv',delimiter=','); S=np.loadtxt('work/S.csv',delimiter=','); w=np.loadtxt('work/w.csv')
nn=lambda v: float('nan') if v is None else float(v)
F={}
for lg in (0,1,3): F[f'lag p{lg}']=lambda x,lg=lg:(lambda r:(r.statistic,r.pvalue))(L.lagged_series_test(x,k=3,p=lg) if lg<3 else L.lagged_series_test(x,k=5,p=3))
F['sroot']=lambda x:(L.signed_root(x)['root'],L.signed_root(x)['adf_t'])
for tp in ('ptest','dfgls'):
    for d in ('const','trend'):
        for lg in (0,2,'bic'): F[f'ers {tp} {d} {lg}']=lambda x,tp=tp,d=d,lg=lg:(lambda r:(r.statistic,r.pvalue,r.lags))(L.ers_test(x,type=tp,det=d,lags=lg))
for d in ('null','min'):
    for m in ('level','both'):
        for lg in (0,1,'aic'): F[f'bt {d} {m} {lg}']=lambda x,d=d,m=m,lg=lg:(lambda r:(r.stat,nn(r.pvalue),r.break_date,r.lags))(L.break_test(x,model=m,date=d,lags=lg,signs=S))
F['bt2']=lambda x:(lambda r:(r.stat,nn(r.pvalue),r.break_date,r.lags))(L.break_test(np.c_[x,w],lags=1,signs=S))
for m in ('level','trend','both'):
    for lg in (0,1,3): F[f'za {m} {lg}']=lambda x,m=m,lg=lg:(lambda r:(r.stat,r.breaks[0]))(L.za_test(x,model=m,lags=lg))
F['bp']=lambda x:tuple(L.bai_perron(x)) ; F['hb']=lambda x:(L.hbpza_test(x).stat,)
F['th']=lambda x:(lambda r:(r.stat,r.pvalue))(L.threshold_test(x,signs=S))
F['jt1']=lambda x:(lambda r:(nn(r.pvalue),r.statistics['vector'],*r.roots))(L.joint_unit_root_test(np.c_[x,w],signs=S))
F['jt2']=lambda x:(lambda r:(nn(r.pvalue),*r.roots))(L.joint_unit_root_test(np.c_[x,w],signs=S,null_lags=1))
F['jt0']=lambda x:(lambda r:(nn(r.pvalue),*r.roots))(L.joint_unit_root_test(np.c_[x,w],k=3,p=0,signs=S,vector='none'))
for d in ('const','trend'):
    F[f'lag {d}']=lambda x,d=d:(lambda r:(r.statistic,r.pvalue))(L.lagged_series_test(x,det=d))
    F[f'alt {d}']=lambda x,d=d:(lambda r:(r.statistic,r.pvalue))(L.alternating_root_test(x,det=d))
    F[f'part {d}']=lambda x,d=d:(lambda r:(r.statistic,r.pvalue))(L.partner_test(x,L.ma_weights(3),det=d))
F['alt s']=lambda x:(lambda r:(r.statistic,r.pvalue))(L.alternating_root_test(x*(-1.)**np.arange(x.size),det='trend'))
F['seg']=lambda x:tuple(v for s in L.segment_adf_test(x) for v in (s['start'],s['end'],s['stat'],s['pvalue']))
F['zalag']=lambda x:(lambda r:(r.stat,r.breaks[0],r.details['lagged-series statistic'],r.reject))(L.za_lagged_test(x))
F['stack']=lambda x:tuple(v for q in L.stacked_rank_test(np.c_[x,w]).table for v in (q['statistic'],q['pvalue']))
F['jt3']=lambda x:(lambda r:(nn(r.pvalue),*r.roots))(L.joint_unit_root_test(np.c_[x,w],signs=S,rank=1,vector='stack'))
F['first']=lambda x:(L.first_eigenvalue_test(x,nsim=1,seed=1).eigenvalue,)
F['roll']=lambda x:tuple(L.rolling_lagged_test(x,window=60,step=20).sign_t)
out=open('work/py.txt','w')
for k,f in F.items():
    for i in range(X.shape[1]):
        try: r=' '.join('%.10g'%v for v in f(X[:,i]))
        except np.linalg.LinAlgError as e: r='SING' if type(e).__name__.startswith(('Sing','_Sing')) else 'RAWLINALG '+str(e)[:60]
        except ValueError as e: r='VAL '+str(e)[:70]
        except Exception as e: r='CRASH '+type(e).__name__+str(e)[:60]
        out.write(f'{k}|{i}|{r}\n')
