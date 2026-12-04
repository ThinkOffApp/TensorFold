"""Capture GDN preparation operands and the remaining attention input norm."""
import argparse,pathlib,json,struct
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True);es=json.loads((a.capture/'layer-index.json').read_text())['entries'];wm=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map']
def plane(l,n):
 ee=sorted([e for e in es if e['layer']==l and e['name']==n],key=lambda e:e['first']);assert len(ee)==2;return b''.join((a.capture/e['file']).read_bytes() for e in ee)
def weight(n):
 with (a.model/wm[n]).open('rb') as f:z=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(z));t=h[n];assert t['dtype']=='BF16';lo,hi=t['data_offsets'];f.seek(8+z+lo);return f.read(hi-lo)
o=a.output/'input35';o.mkdir(exist_ok=True)
for out,n in [('input_h','input.h'),('input_r','input.r'),('expected_h','pre.h'),('input','input.norm')]:(o/(out+'.bin')).write_bytes(plane(35,n))
(o/'norm_weight.bin').write_bytes(weight('language_model.model.layers.35.input_layernorm.weight'))
o=a.output/'pre32';o.mkdir(exist_ok=True)
for n in ['qkv','alpha','beta','conv.in','gdn.q','gdn.k','gdn.v','gdn.decay','gdn.beta']:(o/(n+'.bin')).write_bytes(plane(32,n))
for out,n in [('conv_weight','conv1d.weight'),('a_log','A_log'),('dt_bias','dt_bias')]:(o/(out+'.bin')).write_bytes(weight('language_model.model.layers.32.linear_attn.'+n))
