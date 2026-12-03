"""Extract exact layer35 RoPE inputs; layer32 is GDN and has no RoPE."""
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
es=json.loads((a.capture/'layer-index.json').read_text())['entries']
for kind in ['q','k']:
 for short,name in [('input',f'attn.{kind}norm'),('expected',f'attn.{kind}rope')]:
  ee=sorted([e for e in es if e['layer']==35 and e['name']==name],key=lambda e:e['first']);assert [e['first'] for e in ee]==[0,2048]
  (a.output/f'{kind}-{short}.bin').write_bytes(b''.join((a.capture/e['file']).read_bytes() for e in ee))
