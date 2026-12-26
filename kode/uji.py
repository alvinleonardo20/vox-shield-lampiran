"""Uji akhir: ambang beku, penutur baru yang tidak dipakai saat menyetel."""
from v2 import *; from ev2 import ch; from evalwm import cod,op; import soundfile as sf,glob,os,json,time,sys
from multiprocessing import Pool
J=json.load(open('baru/text.json')); K=list(J); ID=lambda i:2027000+i*7919
def u(i):
    b=K[i]; n='/tmp/u_'+b; rng=np.random.default_rng(i); x=sf.read(f'baru/{b}_A.wav')[0]; o=sf.read(f'baru/{b}_C.wav')[0]; idn=ID(i); y=np.clip(embed(x,idn,2.0,6),-1,1); S=sidik(y); r={'b':b,'pos':{},'neg':{}}
    k=lambda z:cod(z,n,op(16),'ogg'); q=lambda z:putuskan(z,idn,S)
    for c,z in ch(y,n,rng): r['pos'][c]=q(z)
    N=r['neg']; N['Rekaman asli tanpa tanda']=q(k(x)); w=(i+9)%len(K); N['Tanda milik orang lain']=q(k(embed(sf.read(f'baru/{K[w]}_A.wav')[0],ID(w),2.0,6)))
    N['Tanda disalin ke pesan lain']=q(k(embed(o,idn,2.0,6)))
    a=int(rng.uniform(2,14)*SR); L=4*SR; t=y.copy(); t[a:a+L]=o[a:a+L]; N['Sisipan 4 detik']=q(k(t)); a=int(rng.uniform(2,15)*SR); L=2*SR; t=y.copy(); t[a:a+L]=embed(o,idn,2.0,6)[a:a+L]; N['Sisipan 2 detik bertanda']=q(k(t))
    for f in glob.glob(n+'*'): os.remove(f)
    return r
if __name__=='__main__':
    t0=time.time()
    with Pool(2) as Q: R=Q.map(u,range(len(K)),1)
    json.dump(R,open('uji.json','w')); from collections import Counter
    for g in ('pos','neg'):
        for c in R[0][g]: print(g,f'{c:30s}',dict(Counter(r[g][c]['h'] for r in R)),'| etnis',dict(Counter(r[g][c]['h'] for r in R if r['b'][0]=='E')))
    print(time.time()-t0)
