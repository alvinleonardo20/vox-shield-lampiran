"""Uji tambahan: ambang tetap beku. Durasi pendek, gema ruangan, derau orang berbicara, dan rekam ulang dari pengeras suara."""
from v2 import *; from evalwm import cod,op; import soundfile as sf,glob,os,json,time
from scipy.signal import fftconvolve,butter,sosfilt
from multiprocessing import Pool
J=json.load(open('baru/text.json')); K=list(J); ID=lambda i:2027000+i*7919
def rir(rng,rt,d=6.0):
    n=int(rt*1.2*SR); h=rng.standard_normal(n)*10**(-3*np.arange(n)/(rt*SR)); h*=np.sqrt(10**(-d/10)/(h**2).sum()); h[0]=1; return h
def u(i):
    b=K[i]; n='/tmp/t_'+b; rng=np.random.default_rng(9000+i); x=sf.read(f'baru/{b}_A.wav')[0]; o=sf.read(f'baru/{b}_C.wav')[0]; idn=ID(i); r={'b':b,'pos':{},'neg':{}}; k=lambda z:cod(np.clip(z,-1,1),n,op(16),'ogg')
    for d in(5,10,15):
        y=np.clip(embed(x[:d*SR],idn,2.0,6),-1,1); S=sidik(y); r['pos'][f'Durasi {d} detik']=putuskan(k(y),idn,S); r['neg'][f'Tanda disalin, {d} detik']=putuskan(k(embed(o[:d*SR],idn,2.0,6)),idn,S)
    y=np.clip(embed(x,idn,2.0,6),-1,1); S=sidik(y); q=lambda z:putuskan(k(z),idn,S); rms=np.sqrt((y**2).mean())
    r['pos']['Gema kamar 0,4 detik']=q(fftconvolve(y,rir(rng,.4))[:len(y)])
    r['pos']['Gema masjid 1,2 detik']=q(fftconvolve(y,rir(rng,1.2))[:len(y)])
    bb=sum(np.roll(sf.read(f'baru/{K[(i+j)%len(K)]}_C.wav')[0],int(rng.integers(len(y)))) for j in range(3,9)); bb*=rms/np.sqrt((bb**2).mean())
    for s in(20,15): r['pos'][f'Orang berbicara {s} dB']=q(y+bb*10**(-s/20))
    z=sosfilt(butter(4,[250,3800],'band',fs=SR,output='sos'),y); z=fftconvolve(z,rir(rng,.4))[:len(y)]; e=rng.standard_normal(len(y)); r['pos']['Rekam ulang dari pengeras suara']=q(z+e*np.sqrt((z**2).mean())*10**(-25/20))
    for f in glob.glob(n+'*'): os.remove(f)
    return r
if __name__=='__main__':
    t=time.time()
    with Pool(2) as Q: R=Q.map(u,range(len(K)),1)
    json.dump(R,open('uji_tambah.json','w')); from collections import Counter
    for g in('pos','neg'):
        for c in R[0][g]: print(g,f'{c:34s}',dict(Counter(r[g][c]['h'] for r in R)))
    print(time.time()-t)
