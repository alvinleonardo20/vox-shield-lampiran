from ev import *; import glob,json,os,subprocess
from wm import *; from pesq import pesq
J=json.load(open('prompt/text.json')); T=zip_tts(); tx="Ibu saya sedang di kantor polisi, tolong segera kirim uang ke rekening ini."
def ff(x,n,a): sf.write('/tmp/cc.wav',np.clip(x,-1,1),16000,subtype='PCM_16'); subprocess.run(f'ffmpeg -v error -y -i /tmp/cc.wav {a}',shell=True,check=True); return sf.read(n)[0]
op=lambda x: (ff(x,'/tmp/cc_o.wav','-c:a libopus -b:a 16k -application voip /tmp/cc.ogg && ffmpeg -v error -y -i /tmp/cc.ogg -ar 16000 /tmp/cc_o.wav'))
dn=lambda x: ff(x,'/tmp/cc_d.wav','-af afftdn=nr=20:nf=-40 /tmp/cc_d.wav')
R=json.load(open('clone.json')) if os.path.exists('clone.json') else {}
for i,k in enumerate(J):
    while not os.path.exists(f'pc/{k}.wav'): import time; time.sleep(5)
    if k in R: continue
    time.sleep(1) if 'time' in globals() else None
    x,_=sf.read(f'prompt/{k}.wav'); en=emb(sf.read(f'clips/{k}_enrol.wav')[0]); c=sf.read(f'pc/{k}.wav')[0]; idn=1448000+i; y=embed(c,idn,2.0,6)
    A=op(x); B=op(y); D=dn(B); r=dict(pesq_cloak=pesq(16000,x,c,'wb'),pesq_all=pesq(16000,x,y,'wb'))
    s=lambda v:{m:float(en[m]@e) for m,e in emb(v).items()}
    r['prompt_asli']=s(A); r['prompt_lindung']=s(B); de=decode(B); r['wm']=bool(de['ok'] and de['id']==idn); r['ver']=verify(B,idn)[0]; r['ver0']=verify(A,idn)[0]
    for n,p in (('klon_asli',A),('klon_lindung',B),('klon_bersih',D)):
        z=zclone(T,p,J[k]['text'],tx); r[n]=s(z); r['ver_'+n]=verify(z,idn)[0]
    R[k]=r; json.dump(R,open('clone.json','w')); print(k,flush=True)
