"""VOX-Sign: tanda air akustik diferensial antar-subpita (patchwork, informed embedding)."""
import numpy as np, zlib, hashlib
SR=16000; N=512; H=256; B0=11; BW=8; NP=7   # 344-3844 Hz : 14 subpita x250 Hz = 7 pasang
P=256; NB=56                                     # periode 128 bingkai = 4,1 dtk ; 32 bit ID + 24 bit periksa
WIN=np.sqrt(np.hanning(N+1)[:N])
def lfsr(seed,n):
    x=seed&0xffffffff; out=np.empty(n,np.uint32)
    for i in range(n):
        x^=(x<<13)&0xffffffff; x^=x>>17; x^=(x<<5)&0xffffffff; out[i]=x
    return out
_r=lfsr(0x5EED1448,P*NP*2)
SGN=np.where(_r[:P*NP]&0x10000,1.0,-1.0).reshape(P,NP)
_perm=np.argsort(_r[P*NP:],kind='stable'); NC=(NB+6)*3; NS=P*NP//7   # 186 bit tersandi, seperempat unit = pola sinkron
BIT=np.empty(P*NP,int); BIT[_perm[:NS]]=NC; BIT[_perm[NS:]]=np.arange(P*NP-NS)%NC; BIT=BIT.reshape(P,NP)
GEN=(0o133,0o171,0o165); PAR=np.array([bin(i).count('1')&1 for i in range(128)])
def conv(b):
    st=0; o=[]
    for u in list(b)+[0]*6:
        r=(u<<6)|st; o+=[PAR[r&g] for g in GEN]; st=r>>1
    return np.array(o)*2-1
_st=np.arange(64); _u=_st>>5; _p0=(_st<<1)&63; _p1=_p0|1      # keadaan baru s=(u<<5)|(r>>1)
_O0=np.array([PAR[((_u<<6)|_p0)&g] for g in GEN]).T*2-1; _O1=np.array([PAR[((_u<<6)|_p1)&g] for g in GEN]).T*2-1
def viterbi(l):
    l=l.reshape(-1,3); M=np.full(64,-1e9); M[0]=0; T=[]
    for v in l:
        a=M[_p0]+_O0@v; b=M[_p1]+_O1@v; T.append(b>a); M=np.where(b>a,b,a)
    s=0; out=[]
    for t in T[::-1]:
        out.append(s>>5); s=((s<<1)&63)|int(t[s])
    return out[::-1][:NB], M[0]/np.abs(l).sum()
def crc24(b):
    return int.from_bytes(hashlib.sha256(b"VOX"+b).digest()[:3],'big')
def payload(idn):
    b=int(idn).to_bytes(4,'big'); v=(idn<<24)|crc24(b); return np.append(conv([(v>>(NB-1-i))&1 for i in range(NB)]),1)
def stft(x):
    nf=max(1,(len(x)-N)//H+1); idx=np.arange(N)[None]+H*np.arange(nf)[:,None]
    return np.fft.rfft(x[idx]*WIN,axis=1)
def istft(X,L,ref=None):
    y=np.zeros(L); w=np.zeros(L); f=np.fft.irfft(X,N,axis=1)*WIN
    for i in range(len(X)): y[i*H:i*H+N]+=f[i]; w[i*H:i*H+N]+=WIN**2
    return y,w
def feat(X):
    E=(np.abs(X[:,B0:B0+BW*NP*2])**2).reshape(len(X),NP*2,BW).sum(2)
    L=10*np.log10(E+1e-9); return L[:,0::2]-L[:,1::2], 10*np.log10(E.sum(1)+1e-9)
CL=8.0
def embed(x,idn,target=1.6,maxdb=3.0,iters=14):
    x=np.asarray(x,float); bits=payload(idn); y=x.copy(); X0=stft(x); nf=len(X0)
    ph=np.arange(nf)%P; S=SGN[ph]*bits[BIT[ph]]; bi=BIT[ph]; g=np.zeros((nf,NP))
    _,e=feat(X0); act=(e>np.percentile(e,95)-35).astype(float)[:,None]*np.ones((1,NP))
    sec=(np.arange(nf)*H//SR)
    y0,w=istft(X0,len(x)); 
    for k in range(iters):
        d,_=feat(stft(y)); c=np.clip(d,-CL,CL)*S*W
        for b in range(NC+1):
            m=(bi==b)&(act>0); 
            if m.sum(): g[m]+=0.9*max(-1.5,min(1.5,target-c[m].mean()))
        for s in range(sec[-1]+1):
            m=(sec[:,None]==s)&(act>0)
            if m.sum()>40: g[m]+=0.5*max(0,target-c[m].mean())
        g=np.clip(g,0,maxdb)
        G=np.zeros((nf,N//2+1)); 
        for p in range(NP):
            a=B0+BW*2*p; G[:,a:a+BW]=(g[:,p]*S[:,p]*act[:,p]/2)[:,None]; G[:,a+BW:a+2*BW]=-(g[:,p]*S[:,p]*act[:,p]/2)[:,None]
        yy,_=istft(X0*10**(G/20),len(x)); y=np.where(w>1e-3,yy/np.maximum(w,1e-3),x)
        y[:H]=x[:H]; 
    return y
W=np.linspace(1.35,0.65,NP)      # bobot keandalan : pita rendah lebih tahan kompresi
def soft(d,off):
    ph=(np.arange(len(d))+off)%P; v=np.clip(d,-CL,CL)*SGN[ph]*W; bi=BIT[ph].ravel()
    return np.bincount(bi,v.ravel(),NC+1),np.maximum(1,np.bincount(bi,minlength=NC+1))
def decode(y,sub=(0,64,128,192),top=8):
    y=np.asarray(y,float); cands=[]
    for so in sub:
        d,e=feat(stft(y[so:])); d=d*(e>np.percentile(e,95)-35)[:,None]
        for off in range(P):
            s,n=soft(d,off); cands.append((s[NC]/n[NC],so,off,s[:NC]))
    cands.sort(key=lambda t:-t[0])
    for q,so,off,s in cands[:top]:
        b,m=viterbi(s); v=0
        for i in b: v=(v<<1)|int(i)
        idn=v>>24
        if crc24(idn.to_bytes(4,'big'))==(v&0xffffff): return dict(ok=True,id=idn,so=so,off=off,conf=q,mar=m)
    return dict(ok=False,conf=cands[0][0],id=-1)
def trace(y,r,win=1.0,hop=0.25):
    """korelasi lokal per jendela -> bukti keutuhan"""
    d,e=feat(stft(np.asarray(y,float)[r['so']:])); ph=(np.arange(len(d))+r['off'])%P
    c=(np.clip(d,-CL,CL)*SGN[ph]*payload(r['id'])[BIT[ph]]); act=e>np.percentile(e,95)-35
    t=np.arange(0,max(.01,len(y)/SR-win+1e-6),hop); out=[]
    ft=(np.arange(len(d))*H+N/2+r['so'])/SR
    for a in t:
        m=(ft>=a)&(ft<a+win)&act; out.append(c[m].mean() if m.sum()>8 else np.nan)
    return t+win/2,np.array(out)
def verify(y,idn,sub=(0,64,128,192)):
    """verifikasi terarah : sidik yang didaftarkan pemilik dicocokkan langsung ; skor = korelasi terbaik (dB)"""
    y=np.asarray(y,float); pb=payload(idn); K=(SGN*pb[BIT])*W; best=(-9,0,0)
    for so in sub:
        d,e=feat(stft(y[so:])); a=e>np.percentile(e,95)-35; v=np.clip(d,-CL,CL)*a[:,None]; n=len(v)
        Kf=np.array([ (v*K[(np.arange(n)+off)%P]).sum() for off in range(P)])/max(1,a.sum()*NP)
        o=int(Kf.argmax()); best=max(best,(float(Kf[o]),so,o))
    return best
