from cloak import *; torch.manual_seed(1448); os.makedirs('pc',exist_ok=True); J=json.load(open('prompt/text.json'))
for k in J:
    x,_=sf.read(f'prompt/{k}.wav'); sf.write(f'pc/{k}.wav',cloak(x,40,-10),16000); print(k,flush=True)
