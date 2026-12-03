"""Extract exact layer-32 scalar-reference inputs; no model conversion or device work."""
import argparse, hashlib, json, pathlib, struct
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
index=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map'];prefix='language_model.model.layers.32.';names={'words':prefix+'linear_attn.in_proj_qkv.weight','scales':prefix+'linear_attn.in_proj_qkv.scales','biases':prefix+'linear_attn.in_proj_qkv.biases','norm_weight':prefix+'input_layernorm.weight'};receipt={}
for short,name in names.items():
 with (a.model/index[name]).open('rb') as f:
  size=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(size));t=header[name];begin,end=t['data_offsets'];f.seek(8+size+begin);data=f.read(end-begin)
 (a.output/(short+'.bin')).write_bytes(data);receipt[short]={'name':name,**t,'sha256':hashlib.sha256(data).hexdigest()}
entries=json.loads((a.capture/'layer-index.json').read_text())['entries']
for short,name in [('input','input.norm'),('expected','qkv'),('input_h','input.h'),('input_r','input.r')]:
 es=sorted([e for e in entries if e['layer']==32 and e['name']==name],key=lambda e:e['first']);assert es and es[0]['first']==0
 data=b''.join((a.capture/e['file']).read_bytes() for e in es);(a.output/(short+'.bin')).write_bytes(data);receipt[short]={'entries':es,'sha256':hashlib.sha256(data).hexdigest()}
(a.output/'case.json').write_text(json.dumps(receipt,indent=2)+'\n')
