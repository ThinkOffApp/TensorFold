"""Persist the captured layer35 prompt-attention operands without transforming bits."""
import argparse,json,pathlib,hashlib
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);es=json.loads((a.capture/'layer-index.json').read_text())['entries'];r={'rows':4096,'query_heads':24,'kv_heads':4,'dimension':256,'prompt_chunk_rows':2048,'files':{}}
for short,name in [('query','attn.qrope'),('key','attn.krope'),('value','vraw'),('expected','attn.y')]:
 entries=sorted([e for e in es if e['layer']==35 and e['name']==name],key=lambda e:e['first']);assert [e['first'] for e in entries]==[0,2048];data=b''.join((a.capture/e['file']).read_bytes() for e in entries);(a.output/(short+'.bin')).write_bytes(data);r['files'][short]={'name':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
(a.output/'case.json').write_text(json.dumps(r,indent=2)+'\n')
