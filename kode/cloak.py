"""VOX-Cloak: perturbasi adversarial berbatas ambang tutupan (masking) thd 3 pengenal suara; diuji pada 2 pengenal yg tak pernah dilihat."""
import torch,numpy as np,soundfile as sf,glob,sys,onnx2torch,math,os,json,warnings; warnings.filterwarnings('ignore')
import librosa
torch.set_num_threads(2)
M='../models/'
def melbank(nb,nf,sr,lo,hi):
    m=lambda f:1127*np.log(1+f/700); lm,hm=m(lo),m(hi); b=np.zeros((nb,nf//2+1),np.float32); fr=m(np.arange(nf//2+1)*sr/nf); d=(hm-lm)/(nb+1)
    for i in range(nb): l,c,r=lm+i*d,lm+(i+1)*d,lm+(i+2)*d; b[i]=np.clip(np.minimum((fr-l)/(c-l),(r-fr)/(r-c)),0,None)
    b[:,-1]=0; return torch.tensor(b)
MB=melbank(80,512,16000,20,8000); HW=torch.tensor(0.54-0.46*np.cos(2*np.pi*np.arange(400)/399),dtype=torch.float32)
MB2=melbank(80,512,16000,20,7600); PW=torch.tensor((0.5-0.5*np.cos(2*np.pi*np.arange(400)/399))**0.85,dtype=torch.float32)
VAR=[0]
def fbank(x):
    HWx,MBx=((HW,MB),(PW,MB2))[VAR[0]]
    f=(x*32768).unfold(-1,400,160); f=f-f.mean(-1,keepdim=True); f=torch.cat([f[...,:1]*(1-.97),f[...,1:]-.97*f[...,:-1]],-1)*HWx
    P=torch.fft.rfft(f,512).abs()**2; F=torch.log(torch.clamp(P@MBx.T,min=1.19e-7)); return F-F.mean(1,keepdim=True)
R34=onnx2torch.convert(M+'wespeaker_en_voxceleb_resnet34.onnx').eval(); CAM=onnx2torch.convert(M+'wespeaker_en_voxceleb_CAM++.onnx').eval()
class GE(torch.nn.Module):
    def __init__(s): super().__init__(); s.lstm=torch.nn.LSTM(40,256,3,batch_first=True); s.linear=torch.nn.Linear(256,256)
G=GE(); G.load_state_dict({k:v for k,v in torch.load(glob.glob('../v310/lib/python3.10/site-packages/resemblyzer/pretrained.pt')[0],map_location='cpu')['model_state'].items() if k.startswith(('lstm','linear'))}); G.eval()
MG=torch.tensor(librosa.filters.mel(sr=16000,n_fft=400,n_mels=40)); hann=torch.hann_window(400)
def ge2e(x):
    P=torch.stft(x,400,160,window=hann,return_complex=True).abs()**2; m=(MG@P).transpose(1,2); T=m.shape[1]
    w=torch.cat([m[:,i:i+160] for i in range(0,max(1,T-159),80)],0); h=G.lstm(w)[1][0][-1]; e=torch.relu(G.linear(h)); e=torch.nn.functional.normalize(e,dim=1)
    n=len(x); e=e.reshape(-1,n,256).mean(0); return torch.nn.functional.normalize(e,dim=1)
for m in (R34,CAM,G):
    for p in m.parameters(): p.requires_grad_(False)
nz=lambda e:torch.nn.functional.normalize(e,dim=1)
MODELS={'ge2e':ge2e,'resnet34':lambda x:nz(R34(fbank(x))),'campp':lambda x:nz(CAM(fbank(x)))}
w512=torch.sqrt(torch.hann_window(512)+1e-9)
def S(x): return torch.stft(x,512,128,window=torch.hann_window(512),return_complex=True)
def iS(X,L): return torch.istft(X,512,128,window=torch.hann_window(512),length=L)
def cloak(x,steps=40,db=-12.0,lr=0.25,eot=True):
    x=torch.tensor(x,dtype=torch.float32)[None]; X=S(x); A=X.abs()
    k=torch.nn.functional.avg_pool1d(A.transpose(1,2).reshape(-1,1,257),9,1,4).reshape(1,-1,257).transpose(1,2)   # selubung ~ambang tutupan
    f=torch.arange(257)*16000/512; band=((f>120)&(f<7200)).float()[None,:,None]
    B=k*10**(db/20)*band
    T=[None,None]
    with torch.no_grad():
        for v in (0,1): VAR[0]=v; T[v]={n:m(x) for n,m in MODELS.items()}
    U=torch.zeros(1,2,257,X.shape[2]).normal_(0,.05).requires_grad_(True); opt=torch.optim.Adam([U],lr=lr)
    for i in range(steps):
        D=torch.complex(torch.tanh(U[:,0]),torch.tanh(U[:,1]))*B*0.7071; y=iS(X+D,x.shape[1])
        VAR[0]=i%2; y=y[:,int(torch.randint(0,400,(1,))):]
        if eot and i%4>1: 
            # tiruan kompresi : derau 25 dB + batas pita 7 kHz
            y=y+torch.randn_like(y)*y.pow(2).mean().sqrt()*0.05
        l=sum((m(y)*T[VAR[0]][n]).sum()*({'ge2e':2.}.get(n,1.)) for n,m in MODELS.items()); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        D=torch.complex(torch.tanh(U[:,0]),torch.tanh(U[:,1]))*B*0.7071; y=iS(X+D,x.shape[1])
    return y[0].numpy()
