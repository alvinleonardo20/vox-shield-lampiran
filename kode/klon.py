from v2 import *; from ev import zip_tts,zclone,emb; from evalwm import cod,op; import soundfile as sf,json,os
J=json.load(open('baru/text.json')); K=list(J); T=zip_tts(); TH=json.load(open('thr.json')); tx="Ibu, saya sedang di kantor polisi, tolong segera kirim uang ke rekening ini. Jangan telepon dulu, ponsel saya rusak dan saya memakai nomor teman."
R=json.load(open('klon.json')) if os.path.exists('klon.json') else {}
for i,b in enumerate(K):
    if J[b] is None or b in R: continue
    p=sf.read(f'baru/{b}_P.wav')[0]; idn=2027000+i*7919; y=np.clip(embed(sf.read(f'baru/{b}_A.wav')[0],idn,2.0,6),-1,1); S=sidik(y); n='/tmp/k_'+b
    z=zclone(T,p,J[b],tx); z=z/np.sqrt((z**2).mean())*.05; r={'dur':len(z)/SR}
    r['klon']=putuskan(cod(z,n,op(16),'ogg'),idn,S); r['klon+tanda']=putuskan(cod(embed(z,idn,2.0,6),n,op(16),'ogg'),idn,S)
    en=emb(sf.read(f'baru/{b}_C.wav')[0]); e=emb(z); r['mirip']={m:float(en[m]@e[m]) for m in e}; R[b]=r; json.dump(R,open('klon.json','w')); print(b,r['klon']['h'],r['klon+tanda']['h'],{m:round(v,2) for m,v in r['mirip'].items()},flush=True)
