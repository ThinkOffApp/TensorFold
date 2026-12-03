"""Capture-index projection coverage, preserving each fused matrix's prompt split."""
import argparse, hashlib, json, pathlib, struct, subprocess
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);p.add_argument('reference',type=pathlib.Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
index=json.loads((a.capture/'layer-index.json').read_text())['entries'];wm=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map'];headers={};cases=[]
def sha(data):return hashlib.sha256(data).hexdigest()
def tensor(name):
 file=wm[name]
 if file not in headers:
  with (a.model/file).open('rb') as f:size=struct.unpack('<Q',f.read(8))[0];headers[file]=(8+size,json.loads(f.read(size)))
 offset,h=headers[file];t=h[name];begin,end=t['data_offsets']
 with (a.model/file).open('rb') as f:f.seek(offset+begin);data=f.read(end-begin)
 return data,t
plane_cache={}
def plane(layer,name):
 key=(layer,name)
 if key not in plane_cache:
  es=sorted([e for e in index if e['layer']==layer and e['name']==name],key=lambda e:e['first']);assert es and all(e['dtype']=='bf16' for e in es);assert [e['first'] for e in es]==[0,2048];plane_cache[key]=(b''.join((a.capture/e['file']).read_bytes() for e in es),es[0]['width'])
 return plane_cache[key]
for layer in [32,35]:
 specs=[('out.proj','mixer','linear_attn.out_proj' if layer==32 else 'self_attn.o_proj',5120,2,'prompt table:5120x6144'),('gate','post.norm','mlp.gate_proj',34816,1,'fused gate/up prompt table:34816x5120'),('up','post.norm','mlp.up_proj',34816,1,'fused gate/up prompt table:34816x5120'),('down','act','mlp.down_proj',5120,2,'prompt table:5120x17408')]
 if layer==32:specs += [('qkv','input.norm','linear_attn.in_proj_qkv',10240,1,'prompt table:10240x5120'),('z','input.norm','linear_attn.in_proj_z',6240,4,'no prompt override; fused z/b/a M5 split6240x5120=4'),('beta','input.norm','linear_attn.in_proj_b',6240,4,'same fused z/b/a split4'),('alpha','input.norm','linear_attn.in_proj_a',6240,4,'same fused z/b/a split4')]
 else:specs += [('qraw','input.norm','self_attn.q_proj',12288,2,'prompt table:12288x5120'),('kraw','input.norm','self_attn.k_proj',2048,8,'no prompt override; fused k/v M5 split2048x5120=8'),('vraw','input.norm','self_attn.v_proj',2048,8,'same fused k/v split8')]
 for out,inp,module,fused,split,reason in specs:
  case=a.output/f'l{layer}-{out}';case.mkdir(exist_ok=True);x,k=plane(layer,inp);want,n=plane(layer,out);assert len(x)==4096*k*2 and len(want)==4096*n*2;name=f'language_model.model.layers.{layer}.{module}';sources={}
  for short,suffix in [('words','weight'),('scales','scales'),('biases','biases')]:
   data,meta=tensor(name+'.'+suffix);assert meta['dtype']==('U32' if short=='words' else 'BF16');assert meta['shape']==[n,k//(8 if short=='words' else 64)];(case/(short+'.bin')).write_bytes(data);sources[short]={'name':name+'.'+suffix,'sha256':sha(data),'shape':meta['shape']}
  (case/'input.bin').write_bytes(x);(case/'expected.bin').write_bytes(want);(case/'shape.bin').write_bytes(struct.pack('<ii',n,k));meta={'layer':layer,'plane':out,'input':inp,'n':n,'k':k,'fused_n':fused,'split_k':split,'split_reason':reason,'sources':sources,'input_sha256':sha(x),'expected_sha256':sha(want)};(case/'case.json').write_text(json.dumps(meta,indent=2)+'\n')
  for rows in [128,4096]:
   result=case/f'result-{rows}.json';cmd=[str(a.reference),str(case),str(rows),'65',str(split),'0','0','12',str(result)]
   with (case/f'run-{rows}.log').open('w') as log:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
   assert rc==0,(layer,out,rows,rc);meta[f'result_{rows}']=json.loads(result.read_text());print(layer,out,n,k,split,rows,meta[f'result_{rows}']['count'],flush=True)
  cases.append(meta);(a.output/'coverage.json').write_text(json.dumps(cases,indent=2)+'\n')
