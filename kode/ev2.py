from v2 import *; import soundfile as sf,glob,os,json,sys
from evalwm import cod,op; from multiprocessing import Pool
DUR=int(sys.argv[1]) if len(sys.argv)>1 else 20
SP=sorted(glob.glob('clips/*_A.wav'))
def ch(y,n,rng):
    yield 'Kirim biasa',cod(y,n,op(16),'ogg')
    z=cod(y,n,op(16),'ogg'); yield 'Diteruskan sekali lagi',cod(z,n,op(16),'ogg')
    yield 'Kompresi berat 12 kbps',cod(y,n,op(12),'ogg')
    yield 'MP3 32 kbps',cod(y,n,'-c:a libmp3lame -b:a 32k','mp3')
    yield 'Telepon kabel G.711',cod(y,n,'-ar 8000 -c:a pcm_alaw -f wav','g711')
    yield 'Seluler 2G',cod(y,n,'-ar 8000 -c:a libgsm -f gsm','gsm')
    e=rng.standard_normal(len(y)); yield 'Derau ruangan 20 dB',cod(y+e*np.sqrt((y**2).mean()/100),n,op(16),'ogg')
    yield 'Awal terpotong',cod(y[21937:],n,op(16),'ogg')
    yield 'Pembersih derau',cod(y,n,'-af afftdn=nr=20:nf=-40 -f wav','den')
    for s in (.97,1.03): yield f'Kecepatan {"-" if s<1 else "+"}3%',cod(stretch(y,1/s),n,op(16),'ogg')
def load(p,t): 
    x=np.concatenate([sf.read(p)[0],sf.read(p.replace('_A','_B'))[0]]); return x[:DUR*SR]
def g(k):
    p=SP[k]; b=os.path.basename(p)[:-6]; n=f'/tmp/h{DUR}_{b}'; rng=np.random.default_rng(1448+k); idn=1448000+k*7919; wrong=1448000+((k+11)%40)*7919; x=load(p,0); y=embed(x,idn,2.0,6)
    y=np.clip(y,-1,1); S=sidik(y); r=dict(b=b,pos={},wrong={},fp={})
    for c,z in ch(y,n,rng):
        v=verify2(z,idn); r['pos'][c]=v[0]; r['wrong'][c]=verify2(z,wrong)[0]; zz=stretch(z,v[3]) if v[3]!=1 else z; r['fp'][c]=cocok(S,sidik(zz))[0]
    neg={}; o=np.concatenate([sf.read(p.replace('_A','_C'))[0],sf.read(p.replace('_A','_enrol'))[0]])[:DUR*SR]
    u=cod(x,n,op(16),'ogg'); neg['Suara asli tanpa tanda']=(verify2(u,idn)[0],0)
    ot=cod(embed(load(SP[(k+5)%40],0),wrong,2.0,6),n,op(16),'ogg'); neg['Suara orang lain bertanda orang lain']=(verify2(ot,idn)[0],0)
    c=cod(embed(o,idn,2.0,6),n,op(16),'ogg'); v=verify2(c,idn); neg['Tanda disalin ke pesan lain']=(v[0],cocok(S,sidik(c))[0])
    r['neg']=neg
    for f in glob.glob(n+'*'): os.remove(f)
    return r
if __name__=='__main__':
    with Pool(2) as P_: R=P_.map(g,range(40),1)
    json.dump(R,open(f'v2_{DUR}.json','w'))
    A=lambda k,c,f=lambda v:v:np.array([f(r[k][c]) for r in R])
    for c in R[0]['pos']: a=A('pos',c);w=A('wrong',c);q=A('fp',c); print(f'{c:28s} min {a.min():.2f} p5 {np.percentile(a,5):.2f} salahID maks {w.max():.2f} | sidik min {q.min():.3f} med {np.median(q):.3f} | >=.7:{(a>=.7).sum()} >=.65:{(a>=.65).sum()} >=.6:{(a>=.6).sum()}')
    for c in R[0]['neg']: a=A('neg',c); print(f'{c:36s} skor maks {a[:,0].max():.2f} sidik maks {a[:,1].max():.3f}')
