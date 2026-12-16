import pandas as pd, numpy as np, math, random
from scipy.optimize import linprog
u=pd.read_pickle('u_ini.pkl')
solo=u.groupby('carga').familia.agg(lambda x:(x=='CS').all()); u=u[u.carga.isin(solo[solo].index)].copy()
print('cargas 100 % CS:',u.carga.nunique(),'| bobinas:',len(u))
def cota_lp(anchos,Hmax,nmax):
    """Cota inferior RIGUROSA de cargas (solo altura y número de bobinas): relajación lineal por generación de columnas."""
    tipos,dem=np.unique(np.round(anchos).astype(int),return_counts=True); m=len(tipos)
    cols=[np.eye(m)[i]*max(1,min(nmax,Hmax//tipos[i],dem[i])) for i in range(m)]
    for _ in range(600):
        A=np.array(cols).T
        r=linprog(np.ones(A.shape[1]),A_ub=-A,b_ub=-dem,bounds=(0,None),method='highs')
        dual=-r.ineqlin.marginals
        # precio: mochila con altura <= Hmax y <= nmax piezas
        best=np.full((nmax+1,Hmax+1),-1e18); best[0,:]=0; eleccion={}
        capas=[best[0].copy()]
        tabla=[np.zeros(Hmax+1)]; pick=[]
        for k in range(1,nmax+1):
            prev=tabla[-1]; cur=prev.copy(); pk=np.full(Hmax+1,-1)
            for i in range(m):
                w=tipos[i]
                if w<=Hmax:
                    cand=prev[:Hmax+1-w]+dual[i]; better=cand>cur[w:]+1e-12
                    cur[w:][better]=cand[better]; pk[w:][better]=i
            tabla.append(cur); pick.append(pk)
        val=tabla[-1][Hmax]
        if val<=1+1e-9: break
        col=np.zeros(m); cap=Hmax
        for k in range(nmax,0,-1):
            i=pick[k-1][cap]
            if i>=0: col[i]+=1; cap-=tipos[i]
        cols.append(col)
    return math.ceil(r.fun-1e-6), len(anchos)
def cabe(b,it,L):
    H,W,n,emin,emax=b
    return H+it[0]<=L['H'] and W+it[1]<=L['W'] and n+1<=L['n'] and max(emax,it[2])-min(emin,it[2])<=L['de']
def agrega(b,it): return (b[0]+it[0],b[1]+it[1],b[2]+1,min(b[3],it[2]),max(b[4],it[2]))
def mejor_ajuste(items,L):
    bins=[];cont=[]
    for it in items:
        cand=[(L['H']-bins[i][0]-it[0],i) for i in range(len(bins)) if cabe(bins[i],it,L)]
        if cand: i=min(cand)[1]; bins[i]=agrega(bins[i],it); cont[i].append(it)
        else: bins.append((it[0],it[1],1,it[2],it[2])); cont.append([it])
    return cont
def estado(g): return (sum(x[0] for x in g),sum(x[1] for x in g),len(g),min(x[2] for x in g),max(x[2] for x in g))
def optimiza(items,L,seed=0,iters=2500):
    """Búsqueda por destrucción y reconstrucción: vacía unas cargas y reacomoda sus bobinas."""
    rnd=random.Random(seed)
    best=min((mejor_ajuste(o,L) for o in [sorted(items,key=lambda x:-x[0]),sorted(items,key=lambda x:-x[1]),sorted(items,key=lambda x:(-x[0],-x[1]))]),key=len)
    puntaje=lambda s:(len(s),-sum((sum(x[0] for x in g)/L['H'])**2 for g in s))
    for _ in range(iters):
        s=[list(g) for g in best]; k=min(len(s),rnd.randint(2,8))
        orden=sorted(range(len(s)),key=lambda i:sum(x[0] for x in s[i])+rnd.random()*1500)
        quitar=set(orden[:max(1,k//2)])|set(rnd.sample(range(len(s)),k//2))
        sueltos=[x for i in quitar for x in s[i]]; s=[g for i,g in enumerate(s) if i not in quitar]
        sueltos.sort(key=lambda x:-x[0]*(1+0.15*rnd.random()))
        for it in sueltos:
            cand=[(L['H']-sum(x[0] for x in g)-it[0],i) for i,g in enumerate(s) if cabe(estado(g),it,L)]
            if cand: s[min(cand)[1]].append(it)
            else: s.append([it])
        if puntaje(s)<=puntaje(best): best=s
    return len(best)
u['carga_id']=u.carga
alt=u.groupby('carga').ancho.sum(); pes=u.groupby('carga').peso.sum()/1000
bh=u.groupby(['base','carga']).ancho.sum().groupby('base').max()
print('altura usada (mm): máx %d, p99 %d | máximo por base: mín %d, mediana %d'%(alt.max(),alt.quantile(.99),bh.min(),bh.median()))
a_fija=979/60
t0=u.ini.min().normalize()
for dias in (1,3,7):
    u['v']=((u.ini-t0).dt.days//dias)
    res={'actual':0,'cota':0,'opt_amplio':0,'opt_reglas':0}
    for v,g in u.groupby('v'):
        res['actual']+=g.carga.nunique()
        items=[(r.ancho,r.peso/1000,r.esp) for r in g.itertuples()]
        res['cota']+=min(cota_lp(g.ancho.values,4952,5)[0],g.carga.nunique())
        amp=min(min(optimiza(items,dict(H=4952,W=87.0,n=5,de=99),seed=k) for k in (0,1)),g.carga.nunique())
        reg=min(min(optimiza(items,dict(H=4952,W=pes.quantile(.99),n=5,de=1.54),seed=k) for k in (0,1)),g.carga.nunique())
        res['opt_amplio']+=min(amp,reg); res['opt_reglas']+=reg
    a=res['actual']
    print(f"\nventana {dias} día(s) (todas las bobinas de la ventana disponibles a la vez): cargas actuales {a}")
    for k,n in (('cota','MÁXIMO teórico (solo altura y nº de bobinas)'),('opt_amplio','mejor encontrado: altura 4.95 m, 87 t, 5 bobinas'),('opt_reglas','búsqueda + dif. de espesor <=1.54 mm y peso p99')):
        dn=a-res[k]
        print(f"  {n:48s}: {res[k]} cargas | ahorro {dn} ({100*dn/a:.1f} %) | ≈ {dn*a_fija:.0f} h-base ({100*dn*a_fija/(979/60*a+18.45/60*u.peso.sum()/1000):.1f} %)")
