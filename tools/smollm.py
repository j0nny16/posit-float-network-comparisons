#!/usr/bin/env python3
"""smollm.py: SmolLM2 (Apache 2.0) for `story`, as a file of llama2.c, and a text as its tokens

  python3 tools/smollm.py <folder with config.json, model.safetensors and tokenizer.json> <text> <output> <parts> <length>

writes <output>.bin and <output>.ids: <parts> pieces of the text, spread over it evenly, each of <length> int32 with the
token 0 in front. Then: build/story <formats> --model <output>.bin --ids <output>.ids --theta 100000
With - for the text only <output>.bin. Needs numpy, and for a text tokenizers (0.21; 1.0 has another interface). The weights come in bfloat16, so bfloat16 does not change them.
Checked: the same mean loss as with transformers.
"""
import json,struct,sys,numpy as np
folder,text,out,parts,length=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
c=json.load(open(folder+'/config.json')); d,h,L,H,K,V=(c[k] for k in('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','vocab_size'))
raw=open(folder+'/model.safetensors','rb').read(); n=struct.unpack('<Q',raw[:8])[0]; head=json.loads(raw[8:8+n]); print({v['dtype'] for k,v in head.items() if k!='__metadata__'},len(head))
def t(name):
    e=head[name]; a,b=e['data_offsets']; x=raw[8+n+a:8+n+b]
    x=(np.frombuffer(x,'<u2').astype('<u4')<<16).view('<f4') if e['dtype']=='BF16' else np.frombuffer(x,'<f4')
    return x.reshape(e['shape'])
def turned(w,heads):   # Hugging Face keeps the pairs of RoPE as two halves, llama2.c side by side
    hs=w.shape[0]//heads; return w.reshape(heads,2,hs//2,d).transpose(0,2,1,3).reshape(-1,d)
p='model.layers.%d.'
with open(out+'.bin','wb') as f:
    f.write(struct.pack('<7i',d,h,L,H,K,V,length))
    w=lambda x:f.write(x.astype('<f4').tobytes())
    w(t('model.embed_tokens.weight'))
    for name,fix in(('input_layernorm',None),('self_attn.q_proj',H),('self_attn.k_proj',K),('self_attn.v_proj',None),('self_attn.o_proj',None),('post_attention_layernorm',None),('mlp.gate_proj',None),('mlp.down_proj',None),('mlp.up_proj',None)):
        for l in range(L):
            x=t(p%l+name+'.weight'); w(turned(x,fix) if fix else x)
    w(t('model.norm.weight')); w(np.zeros(length*(d//H)))
if text=='-': sys.exit()
from tokenizers import Tokenizer
tok=Tokenizer.from_file(folder+'/tokenizer.json'); ids=tok.encode(open(text).read()).ids; print(len(ids),'tokens in the text')
step=len(ids)//parts
np.array([[0]+ids[i*step:i*step+length-1] for i in range(parts)],'<i4').tofile(out+'.ids'); print(parts,'x',length)
