import collections,sys,math
rd=lambda f:[l.rstrip('\n').split('|',2) for l in open(f)]
a,b=rd('work/py.txt'),rd('work/R.txt'); N=open('work/names').read().split('\n'); c=collections.Counter(); bad=[]
def isn(s):
    try: return all(float('nan' if z=='na' else z) or True for z in s.lower().split())
    except ValueError: return False
assert len(a)==len(b)>0,('files of different length',len(a),len(b))
for u,v in zip(a,b):
    assert u[:2]==v[:2]; p,q=u[2].strip(),v[2].strip()
    if isn(p) and isn(q):
        x=[float('nan' if z=='na' else z) for z in p.lower().split()]; y=[float('nan' if z=='na' else z) for z in q.lower().split()]
        ok=len(x)==len(y) and all((i!=i and j!=j) or i==j or abs(i-j)<=1e-5*max(1,abs(i)) for i,j in zip(x,y)); k='value same' if ok else 'VALUE DIFF'
    elif not isn(p) and not isn(q): k='both '+p.split()[0] if p.split()[0]==q.split()[0] else 'CLASS DIFF'; ok=k[0]=='b'
    else: k,ok='ONE ERRS',False
    if 'CRASH' in p or 'RAWL' in p: k='CRASH';ok=False
    c[k]+=1
    if not ok: bad.append((k,u[0],N[int(u[1])],p[:90],q[:90]))
print(len(a),dict(c))
for x in bad[:int(sys.argv[1])]: print(x)
