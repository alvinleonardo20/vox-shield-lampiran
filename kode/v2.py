"""VOX-Sign v2: pencarian kecepatan, verifikasi terarah, segel isi (sidik ucapan)."""
from wm import *
from scipy.signal import resample_poly
from fractions import Fraction
from scipy.ndimage import zoom
SUB=(0,128)
def stretch(y,s):
    n=int(round(len(y)*s)); return np.interp(np.arange(n)/s,np.arange(len(y)),y)
def corrmap(y,K,sub=SUB):
    """korelasi melingkar K(P,NP) thd fitur, FFT"""
    best=(-9,0,0)
    for so in sub:
        d,e=feat(stft(y[so:])); a=e>np.percentile(e,95)-35; v=np.clip(d,-CL,CL)*a[:,None]; f=np.zeros((P,NP)); np.add.at(f,np.arange(len(v))%P,v)
        c=np.fft.ifft((np.conj(np.fft.fft(f,axis=0))*np.fft.fft(K,axis=0)).sum(1)).real/max(1,a.sum()*NP)
        o=int(c.argmax()); best=max(best,(float(c[o]),so,o))
    return best
def verify2(y,idn,wide=True):
    """cek terarah: 'benarkah ini suara si pemilik?'  -> skor, faktor kecepatan"""
    y=np.asarray(y,float); K=(SGN*payload(idn)[BIT])*W; b=corrmap(y,K)+(1.0,)
    if b[0]>=.75 or not wide: return b
    L=len(y); z=y[:min(L,10*SR)]; g=np.arange(.95,1.0501,.0015); r=sorted(((corrmap(stretch(z,s),K,(0,))[0],s) for s in g),reverse=True)[:4]
    for _,s in r:
        for t in s+np.arange(-.0012,.00121,.0004): c=corrmap(stretch(y,t),K); b=max(b,c+(t,))
    return b
# sidik isi : 16 bit tiap 32 ms dari selisih energi 17 pita
FE=np.geomspace(300,3000,18)
def sidik(y):
    y=np.asarray(y,float); n=(len(y)-2048)//512; fr=y[np.arange(2048)[None]+512*np.arange(n)[:,None]]*np.hanning(2048); S=np.abs(np.fft.rfft(fr,axis=1))**2; f=np.arange(1025)*SR/2048
    E=np.log(np.stack([S[:,(f>=a)&(f<b)].sum(1) for a,b in zip(FE[:-1],FE[1:])],1)+1e-6); D=E[:,:-1]-E[:,1:]; D=D-0.5*(np.roll(D,4,0)); return D>np.median(D,axis=0)
def cocok(a,b,maxs=70):
    """kecocokan bit terbaik (0..1) + peta per detik"""
    best=(0,0)
    for s in range(-maxs,maxs+1):
        i0,j0=max(0,s),max(0,-s); m=min(len(a)-i0,len(b)-j0)
        if m<60: continue
        best=max(best,(float((a[i0:i0+m]==b[j0:j0+m]).mean()),s))
    return best
def peta(S,y,s0):
    """kecocokan sidik per jendela 1 dtk (langkah .25) thd sidik terdaftar"""
    b=sidik(y); i0,j0=max(0,s0),max(0,-s0); m=min(len(S)-i0,len(b)-j0); q=(S[i0:i0+m]==b[j0:j0+m]).mean(1); w=31
    t=np.arange(0,max(1,m-w),8); return (t+j0+w/2)*512/SR,np.array([q[i:i+w].mean() for i in t])
TS,TT,TL,NL=.65,.50,.68,5     # ambang sidik, tanda, lokal, jumlah jendela berturut (ditetapkan pada 40 penutur kalibrasi)
def putuskan(y,idn,S):
    v=verify2(y,idn); 
    if v[0]<TT: return dict(h='tanpa tanda',tanda=v[0],sidik=0.)
    z=stretch(y,v[3]) if v[3]!=1 else y; f,s=cocok(S,sidik(z))
    if f<TS: return dict(h='isi berbeda',tanda=v[0],sidik=f)
    t,q=peta(S,z,s); run=m=0; lo=[]
    for u,a in zip(t,q):
        run=run+1 if a<TL else 0; m=max(m,run); lo+= [float(u)] if a<TL else []
    return dict(h='ada sisipan' if m>=NL else 'asli',tanda=v[0],sidik=f,run=m,lo=lo,qmin=float(q.min()))
