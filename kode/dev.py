from ev2 import *
from v2 import *
def d(k):
    p=SP[k]; b=os.path.basename(p)[:-6]; n=f'/tmp/d_{b}'; rng=np.random.default_rng(k); idn=1448000+k*7919; x=load(p,0); y=np.clip(embed(x,idn,2.0,6),-1,1); S=sidik(y); r={}
    for c,z in ch(y,n,rng): r[c]=putuskan(z,idn,S)
    o=sf.read(p.replace('_A','_C'))[0]
    for L in (2,3,4):
        a=int(rng.uniform(2,17-L)*SR); t=y.copy(); t[a:a+L*SR]=o[a%SR:a%SR+L*SR]; r[f'sisip{L}']=putuskan(cod(t,n,op(16),'ogg'),idn,S)
        t[a:a+L*SR]=embed(o,idn,2.0,6)[a%SR:a%SR+L*SR]; r[f'sisip{L}+tanda']=putuskan(cod(t,n,op(16),'ogg'),idn,S)
    for f in glob.glob(n+'*'): os.remove(f)
    return r
if __name__=='__main__':
    with Pool(2) as Q: R=Q.map(d,range(40),1)
    json.dump(R,open('dev.json','w'))
    from collections import Counter
    for c in R[0]: print(f'{c:26s}',dict(Counter(r[c]['h'] for r in R)),'qmin',round(min(r[c].get('qmin',9) for r in R),2),round(np.median([r[c].get('qmin',9) for r in R]),2),'run',max(r[c].get('run',0) for r in R),min(r[c].get('run',0) for r in R))
