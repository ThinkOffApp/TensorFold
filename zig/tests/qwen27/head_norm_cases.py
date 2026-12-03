"""Exact layer-35 attention head-norm inputs, gains and expected planes."""
import argparse,json,pathlib,struct,hashlib
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
entries=json.loads((a.capture/'layer-index.json').read_text())['entries'];wm=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map']
for kind,heads,stride in [('q',24,512),('k',4,256)]:
 out=a.output/kind;out.mkdir(exist_ok=True);info={'heads':heads,'width':256,'head_stride':stride,'token_stride':heads*stride,'rows':4096,'gain_shift':False,'epsilon':1e-6,'sha256':{}}
 for short,name in [('input',kind+'raw'),('expected','attn.'+kind+'norm')]:
  es=sorted([e for e in entries if e['layer']==35 and e['name']==name],key=lambda e:e['first']);assert [e['first'] for e in es]==[0,2048];data=b''.join((a.capture/e['file']).read_bytes() for e in es);(out/(short+'.bin')).write_bytes(data);info['sha256'][short]=hashlib.sha256(data).hexdigest()
 name=f'language_model.model.layers.35.self_attn.{kind}_norm.weight'
 with (a.model/wm[name]).open('rb') as f:n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));t=h[name];assert t['dtype']=='BF16' and t['shape']==[256];lo,hi=t['data_offsets'];f.seek(8+n+lo);data=f.read(hi-lo)
 (out/'gain.bin').write_bytes(data);info['sha256']['gain']=hashlib.sha256(data).hexdigest();(out/'shape.bin').write_bytes(struct.pack('<iiii',heads,256,heads*stride,stride));(out/'case.json').write_text(json.dumps(info,indent=2)+'\n')
