"""Prepare isolated replay commands. Default NEVER builds or runs CUDA.

--execute is for a later explicitly released GPU window; invokes an already
built binary only. Keep the receipt UNCOMPILED/UNRUN until then.
"""
import argparse,pathlib,json,hashlib,subprocess,struct,datetime
p=argparse.ArgumentParser();p.add_argument('artifacts',type=pathlib.Path);p.add_argument('--binary',type=pathlib.Path);p.add_argument('--execute',action='store_true');p.add_argument('--phase',choices=['all','native','portable','preparation'],default='all');a=p.parse_args();P=a.artifacts.resolve();out=P/'portable-cuda-replay';out.mkdir(exist_ok=True);results=out/'results';results.mkdir(exist_ok=True);jobs=[]
def job(name,op,case,expected,param=0,extra=None):
 c=P/case;e=P/expected
 assert c.is_dir() and e.is_file(),(c,e)
 jobs.append({'name':name,'op':op,'case':case,'rows':4096,'expected':expected,'param':param,'extra_outputs':extra or {}})
for e in json.loads((P/'projection-coverage/coverage.json').read_text()):
 c=f"projection-coverage/l{e['layer']}-{e['plane']}";job(f"l{e['layer']}-{e['plane']}",'P',c,c+'/expected.bin',e['split_k'])
job('inputnorm32','B','scalar4096','norm-portable-timing-mode2.bf16')
job('inputnorm35','B','preparation-cases/input35','preparation-cases/input35/portable-norm.bf16')
for l in [32,35]:
 c=f'remaining-cases/post{l}';job(f'postnorm{l}','B',c,c+'/portable-norm.bf16')
for k in ['q','k']:
 c=f'headnorm-cases/{k}';job('headnorm-'+k,'H',c,c+'/expected.bin')
job('attention','A','attention-case','attn-host4096-poly.json.bf16')
(P/'rope-case/frequencies.f32').write_bytes((P/'rope-poly.frequencies.f32').read_bytes())
for k,h in [('q',24),('k',4)]:job('rope-'+k,'R-'+k,'rope-case','rope-poly.'+k+'.bf16',h)
job('gdn','G','remaining-cases/gdn32','remaining-cases/gdn32/gdn.y.bin')
job('mixer','M','remaining-cases/gdn32','mixer-portable-2.bf16')
job('preparation','D','preparation-cases/pre32','preparation-portable.gdn.q.bin',extra={'.k.bf16':'preparation-portable.gdn.k.bin','.v.bf16':'preparation-portable.gdn.v.bin','.decay.f32':'preparation-portable.gdn.decay.bin','.beta.bf16':'preparation-portable.gdn.beta.bin'})
manifest={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PLAN ONLY; no compilation/execution inferred','scope':'Standalone opt-in test executable, no serving integration. No build/run before explicit Spark release.','jobs':jobs,'source_sha256':hashlib.sha256(pathlib.Path(__file__).with_name('portable_replay.cu').read_bytes()).hexdigest()};(out/'plan.json').write_text(json.dumps(manifest,indent=2));print('Prepared',len(jobs),'jobs; '+('executing explicitly supplied binary' if a.execute else 'plan only, no build or execution'))
if a.execute:
 if not a.binary or not a.binary.is_file():p.error('--execute requires --binary pointing to an already built test executable')
 reports=[]
 selected=[j for j in jobs if a.phase=='all' or (a.phase=='native' and j['op'] in ['P','H','G']) or (a.phase=='portable' and j['op'] in ['B','A','R-q','R-k','M']) or (a.phase=='preparation' and j['op']=='D')]
 for j in selected:
  pref=results/j['name'];cmd=[str(a.binary.resolve()),j['op'],str(P/j['case']),'4096',str(P/j['expected']),str(pref),str(j['param'])];run=subprocess.run(cmd);r={'name':j['name'],'returncode':run.returncode,'command':cmd}
  f=pathlib.Path(str(pref)+'.json')
  if f.exists():r['result']=json.loads(f.read_text())
  for suffix,expected in j['extra_outputs'].items():
   actual=pathlib.Path(str(pref)+suffix);want=P/expected;item=4 if suffix.endswith('.f32') else 2
   if not actual.exists():r.setdefault('extra',{})[suffix]={'missing':True};continue
   aa=actual.read_bytes();bb=want.read_bytes();assert len(aa)==len(bb);count=sum(aa[i:i+item]!=bb[i:i+item] for i in range(0,len(aa),item));r.setdefault('extra',{})[suffix]={'differing':count,'total':len(aa)//item}
  reports.append(r);(out/('run-results-'+a.phase+'.json')).write_text(json.dumps(reports,indent=2));print(j['name'],r,flush=True)
 manifest['status']='EXECUTED; build provenance requires a separate compiler receipt';manifest['run_results']='run-results-'+a.phase+'.json';manifest['executed_phase']=a.phase;(out/'plan.json').write_text(json.dumps(manifest,indent=2))
 if any(r['returncode'] or any(v.get('differing',0) or v.get('missing') for v in r.get('extra',{}).values()) for r in reports):raise SystemExit(1)
