import sherpa_onnx as so,numpy as np,soundfile as sf
M='../models/'
F={'resnet34':'wespeaker_en_voxceleb_resnet34.onnx','campp':'wespeaker_en_voxceleb_CAM++.onnx','titanet':'nemo_en_titanet_small.onnx','eres2net':'3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx'}
X={k:so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=M+f,num_threads=2)) for k,f in F.items()}
def emb(x):
    o={}
    for k,e in X.items():
        s=e.create_stream(); s.accept_waveform(16000,np.asarray(x,np.float32)); s.input_finished(); v=np.array(e.compute(s)); o[k]=v/np.linalg.norm(v)
    return o
P=M+'sherpa-onnx-pocket-tts-int8-2026-01-26/'
def tts():
    c=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(pocket=so.OfflineTtsPocketModelConfig(lm_flow=P+'lm_flow.int8.onnx',lm_main=P+'lm_main.int8.onnx',encoder=P+'encoder.onnx',decoder=P+'decoder.int8.onnx',text_conditioner=P+'text_conditioner.onnx',vocab_json=P+'vocab.json',token_scores_json=P+'token_scores.json'),num_threads=2))
    return so.OfflineTts(c)
def clone(T,x,text,seed=0):
    g=so.GenerationConfig(); g.reference_audio=np.asarray(x,np.float32); g.reference_sample_rate=16000; g.num_steps=5
    g.extra={'seed':str(seed)}
    a=T.generate(text,g); from scipy.signal import resample_poly
    from math import gcd; d=gcd(16000,a.sample_rate); return resample_poly(np.array(a.samples),16000//d,a.sample_rate//d)
Z=M+'sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/'
def zip_tts():
    c=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(zipvoice=so.OfflineTtsZipvoiceModelConfig(tokens=Z+'tokens.txt',encoder=Z+'encoder.int8.onnx',decoder=Z+'decoder.int8.onnx',vocoder=M+'vocos_24khz.onnx',data_dir=Z+'espeak-ng-data',lexicon=Z+'lexicon.txt'),num_threads=2))
    return so.OfflineTts(c)
def zclone(T,x,ref,text):
    from scipy.signal import resample_poly
    g=so.GenerationConfig(); g.reference_audio=np.asarray(x,np.float32); g.reference_sample_rate=16000; g.reference_text=ref; g.num_steps=4
    a=T.generate(text,g); return resample_poly(np.array(a.samples),2,3)
