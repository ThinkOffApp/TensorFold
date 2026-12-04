"""Local, test-only interleaved timing driver; no serving or CUDA operations.

Each cycle visits all definitions, reversing visit order on alternating cycles.
For probes with three internal timed runs, preselect the FIRST (never minimum).
All raw results and additional timings remain archived. Prompt attention reports
one total across its two 2048-row command buffers. One entire invocation per
mode is discarded before cycles begin; per-probe internal warmups also remain.
"""
import argparse,json,pathlib,subprocess,statistics,datetime
p=argparse.ArgumentParser();p.add_argument('artifacts',type=pathlib.Path);p.add_argument('repo',type=pathlib.Path);p.add_argument('--only');p.add_argument('--samples',type=int,default=20);a=p.parse_args();out=a.artifacts/'interleaved-cost';out.mkdir(exist_ok=True)
P=a.artifacts;R=a.repo;metal=R/'zig/kernels/metal';groups=[]
groups.append(('inputnorm35',[0,2],lambda m,pref:[P/'norm_probe',P/'preparation-cases/input35',metal/'qwen27/norm_xs.metal',pref,str(m),'timing'],'.timing.json','gpu_command_buffer_ms','first'))
groups.append(('preparation32',[0,1,2],lambda m,pref:[P/'preparation_probe',P/'preparation-cases/pre32',metal/'core/deltanet.metal',metal/'core/deltanet_slots.metal',pref,str(m),'timing'],'.json','gpu_ms','first'))
groups.append(('attention',[0,2],lambda m,pref:[P/'attention_prompt_replay',P/'attention-case',metal,'4096',pref,str(m)],'.json','gpu_command_buffer_ms','sum'))
groups.append(('inputnorm32',[0,2,3],lambda m,pref:[P/'norm_probe',P/'scalar4096',metal/'qwen27/norm_xs.metal',pref,str(m),'timing'],'.timing.json','gpu_command_buffer_ms','first'))
for layer in [32,35]:groups.append((f'postnorm{layer}',[0,2],lambda m,pref,layer=layer:[P/'norm_probe',P/f'remaining-cases/post{layer}',metal/'qwen27/norm_xs.metal',pref,str(m),'timing'],'.timing.json','gpu_command_buffer_ms','first'))
groups.append(('rope',[0,2],lambda m,pref:[P/'rope_probe',P/'rope-case',metal/'qwen27/glue.metal',pref,str(m),'4096'],'.json',None,'heads'))
groups.append(('mixer32',[0,1,2],lambda m,pref:[P/'mixer_probe',P/'remaining-cases/gdn32',metal/'core/deltanet.metal',pref,str(m),'timing'],'.json','gpu_ms','first'))
report={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'policy':__doc__,'groups':{}}
if a.only and (P/'interleaved-cost-results.json').exists():report=json.loads((P/'interleaved-cost-results.json').read_text())
for name,modes,command,suffix,key,how in groups:
 if a.only and name!=a.only:continue
 entries={str(m):[] for m in modes}
 for cycle in range(-1,a.samples):
  for mode in (modes if cycle%2==0 else list(reversed(modes))):
   pref=out/f'{name}-mode{mode}-cycle{cycle}';cmd=list(map(str,command(mode,pref)));subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
   result=json.loads(pathlib.Path(str(pref)+suffix).read_text())
   if how=='sum':value=sum(result[key])
   elif how=='heads':value={h:result[h]['gpu_ms'][0] for h in ['q','k']}
   else:value=result[key][0]
   if cycle>=0:entries[str(mode)].append({'cycle':cycle,'ms':value,'raw':str(pref)+suffix})
   # Keep source, JSON and native primitive dumps, but avoid gigabytes of duplicate
   # output planes. Numerical equality was established separately before timing.
   for f in out.glob(pref.name+'*'):
    if f.suffix in ['.bf16'] or f.name.endswith('.exp.f32') or f.name.endswith('.stats.f32') or f.name.endswith('.native.f32') or f.name.endswith('.portable-trig.f32') or f.name.endswith('.bin'):f.unlink()
 summary={}
 for mode,es in entries.items():
  if how=='heads':summary[mode]={h:{'median_ms':statistics.median(e['ms'][h] for e in es),'min_ms':min(e['ms'][h] for e in es)} for h in ['q','k']}
  else:summary[mode]={'median_ms':statistics.median(e['ms'] for e in es),'min_ms':min(e['ms'] for e in es)}
 report['groups'][name]={'samples_per_mode':a.samples,'samples':entries,'summary':summary};(P/'interleaved-cost-results.json').write_text(json.dumps(report,indent=2));print(name,summary,flush=True)
