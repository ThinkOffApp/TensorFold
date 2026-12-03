"""Extract exact recurrent and residual-normalization cases from the capture."""
import argparse,json,pathlib,struct
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
es=json.loads((a.capture/'layer-index.json').read_text())['entries'];wm=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map']
def plane(layer,name):
 ee=sorted([e for e in es if e['layer']==layer and e['name']==name],key=lambda e:e['first']);assert len(ee)==2,(layer,name);return b''.join((a.capture/e['file']).read_bytes() for e in ee)
def weight(name):
 with (a.model/wm[name]).open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));t=h[name];lo,hi=t['data_offsets'];f.seek(8+n+lo);return f.read(hi-lo),t
for layer in [32,35]:
 o=a.output/f'post{layer}';o.mkdir(exist_ok=True)
 for out,name in [('input_h','pre.h'),('input_r','out.proj'),('input','post.norm'),('expected_h','post.h')]: (o/(out+'.bin')).write_bytes(plane(layer,name))
 w,t=weight(f'language_model.model.layers.{layer}.post_attention_layernorm.weight');assert t['dtype']=='BF16';(o/'norm_weight.bin').write_bytes(w)
o=a.output/'gdn32';o.mkdir(exist_ok=True)
for name in ['gdn.q','gdn.k','gdn.v','gdn.decay','gdn.beta','gdn.y','state.in','state.out','z','mixer']:(o/(name+'.bin')).write_bytes(plane(32,name))
names=[n for n in wm if '.layers.32.' in n and ('norm' in n)];print(names)
for name in names:
 if '.linear_attn.norm.' in name:
  w,t=weight(name);(o/'norm_weight.bin').write_bytes(w);(o/'norm_weight.json').write_text(json.dumps(t))
