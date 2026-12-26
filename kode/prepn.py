import glob,os,re,json,random,zipfile,io,numpy as np,soundfile as sf
random.seed(2027); os.makedirs('/home/claude/work/exp/baru',exist_ok=True); D='/home/claude/work/data/'; J={}
zs=sorted(glob.glob(D+'z/*.zip'))+sorted(glob.glob(D+'data_indsp_newstra_ethnicsr/speech/16kHz/*/*.zip'))
def rd(z,n):
    x,sr=sf.read(io.BytesIO(z.read(n))); assert sr==16000; a=np.where(np.abs(x)>.02*np.abs(x).max())[0]; x=x[max(0,a[0]-800):a[-1]+800]; return x/max(1e-6,np.sqrt((x**2).mean()))*.05
def tx(n):
    m=re.search(r'_(news|traEth|traInd)_(\d+)',n)
    if '_Jaw_' in n or '_Snd_' in n or '_Bli_' in n or '_Btk_' in n: return None
    p=D+f'txt/all_transcript/news_{m[2]}.txt'; return ' '.join(w.strip() for w in open(p) if '|' not in w)
for f in zs:
    z=zipfile.ZipFile(f); fs=sorted(n for n in z.namelist() if n.endswith('.wav') and '_traInd_' not in n and '__MACOSX' not in n); random.shuffle(fs); b='_'.join(os.path.basename(fs[0]).split('_')[:3]); eth=b.split('_')[2] in('Jaw','Snd','Bli','Btk'); b=('E' if eth else 'N')+b
    def cat(s):
        o=[];n=0
        while n<s*16000: x=rd(z,fs.pop()); o.append(x); n+=len(x)
        return np.concatenate(o)[:s*16000]
    for k in 'AC': sf.write(f'../exp/baru/{b}_{k}.wav',np.clip(cat(20),-.99,.99),16000,subtype='PCM_16')
    if not eth:
        o=[];t=[];n=0
        while n<6*16000:
            q=fs.pop(); x=rd(z,q)
            if 1.5<len(x)/16000<6: o.append(x);t.append(tx(q));n+=len(x)
        sf.write(f'../exp/baru/{b}_P.wav',np.clip(np.concatenate(o),-.99,.99),16000,subtype='PCM_16'); J[b]=', '.join(t)
    else: J[b]=None
json.dump(J,open('../exp/baru/text.json','w')); print(len(J),sum(v is None for v in J.values()))
