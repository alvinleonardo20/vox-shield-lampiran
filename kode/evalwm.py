import numpy as np,soundfile as sf,glob,subprocess,sys,json,os
from wm import *; from pesq import pesq; from multiprocessing import Pool
from scipy.signal import resample_poly
SRC=sys.argv[1] if len(sys.argv)>1 else 'clips'; TG,MX=2.0,6
def sh(c): subprocess.run(c,shell=True,check=True)
def cod(y,n,enc,ext,pre='',ar=16000):
    sf.write(n+'.wav',np.clip(y,-1,1),16000,subtype='PCM_16'); sh(f'ffmpeg -v error -y -i {n}.wav {pre} {enc} {n}.{ext} && ffmpeg -v error -y -i {n}.{ext} -ar 16000 -ac 1 {n}_o.wav'); return sf.read(n+'_o.wav')[0]
op=lambda b:f'-c:a libopus -b:a {b}k -application voip'
def attacks(y,n,rng):
    yield 'Tanpa serangan',y
    yield 'Opus 24 kbps',cod(y,n,op(24),'ogg')
    yield 'Opus 16 kbps',cod(y,n,op(16),'ogg')
    z=cod(y,n,op(16),'ogg'); yield 'Opus 16 kbps, diteruskan dua kali',cod(z,n,op(16),'ogg')
    yield 'Opus 12 kbps',cod(y,n,op(12),'ogg')
    yield 'MP3 32 kbps',cod(y,n,'-c:a libmp3lame -b:a 32k','mp3')
    yield 'Telepon G.711 8 kHz',cod(y,n,'-ar 8000 -c:a pcm_alaw','wav2 -f wav'.split()[0]) if 0 else cod(y,n,'-ar 8000 -c:a pcm_alaw -f wav','g711')
    yield 'Seluler GSM 13 kbps',cod(y,n,'-ar 8000 -c:a libgsm -f gsm','gsm')
    e=rng.standard_normal(len(y)); yield 'Derau 20 dB',y+e*np.sqrt((y**2).mean()/100)
    yield 'Awal terpotong 1,37 detik',y[21937:]
    yield 'Pembersih derau (afftdn)',cod(y,n,'-af afftdn=nr=20:nf=-40','wav3'.replace('3','')) if 0 else cod(y,n,'-af afftdn=nr=20:nf=-40 -f wav','den')
    yield 'Kecepatan +2%',resample_poly(y,50,51)
def f(p):
    x,_=sf.read(p); b=os.path.basename(p)[:-4]; n='/tmp/e_'+b; rng=np.random.default_rng(abs(hash(b))%2**32 if 0 else sum(map(ord,b))); idn=int(rng.integers(1,2**32)); y=embed(x,idn,TG,MX)
    sf.write(n+'_w.wav',np.clip(y,-1,1),16000,subtype='PCM_16'); y=sf.read(n+'_w.wav')[0]
    res={k:(lambda r:bool(r['ok'] and r['id']==idn))(decode(z)) for k,z in attacks(y,n,rng)}
    fp=[bool(decode(z)['ok']) for z in (x,cod(x,n,op(16),'ogg'))]
    # sisipan : ganti 3 dtk tengah dgn ujaran lain penutur sama
    o=sf.read(p.replace('_A.wav','_C.wav').replace('_B.wav','_C.wav'))[0]; a=int(rng.uniform(2.5,4.5)*SR); L=3*SR; t=y.copy(); t[a:a+L]=o[a:a+L]; t=cod(t,n,op(16),'ogg'); r=decode(t)
    sp=dict(ok=bool(r['ok'] and r['id']==idn))
    full=cod(y,n,op(16),'ogg'); r2=decode(full)
    if sp['ok']:
        tt,c=trace(t,r); sp['in']=[float(v) for u,v in zip(tt,c) if a/SR+.5<=u<=(a+L)/SR-.5]; sp['out']=[float(v) for u,v in zip(tt,c) if u<=a/SR-.5 or u>=(a+L)/SR+.5]; sp['t']=[float(v) for v in tt]; sp['c']=[float(v) for v in c]; sp['a']=a/SR
    if r2['ok']: tt,c=trace(full,r2); sp['utuh']=[float(v) for v in c]
    for g in glob.glob(n+'*'): os.remove(g)
    return dict(clip=b,res=res,fp=fp,pesq=pesq(16000,x,y,'wb'),snr=float(10*np.log10((x**2).sum()/((x-y)**2).sum())),sp=sp)
if __name__=='__main__':
    fs=sorted(glob.glob(SRC+'/*_A.wav')+glob.glob(SRC+'/*_B.wav'))
    with Pool(2) as p: R=p.map(f,fs,1)
    json.dump(R,open(sys.argv[2] if len(sys.argv)>2 else 'wm_res.json','w'))
    for k in R[0]['res']: print(k,sum(r['res'][k] for r in R),'/',len(R))
    print('FP',sum(sum(r['fp']) for r in R),'/',2*len(R),'PESQ',np.mean([r['pesq'] for r in R]),min(r['pesq'] for r in R),'SNR',np.mean([r['snr'] for r in R]))
    I=np.concatenate([r['sp'].get('in',[]) for r in R]);O=np.concatenate([r['sp'].get('out',[]) for r in R]);U=np.concatenate([r['sp'].get('utuh',[]) for r in R])
    print('splice ok',sum(r['sp']['ok'] for r in R),np.nanmean(I),np.nanstd(I),np.nanmean(O),np.nanstd(O),np.nanpercentile(O,[1,5]),np.nanpercentile(I,[90,95,99]),np.nanpercentile(U,[1,5]))
