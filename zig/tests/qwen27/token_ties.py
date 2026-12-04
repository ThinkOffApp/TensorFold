"""Annotate deterministic top-1 changes using exact saved BF16 scores."""
import argparse,pathlib,json,struct,statistics
p=argparse.ArgumentParser();p.add_argument('native',type=pathlib.Path);p.add_argument('candidate',type=pathlib.Path);p.add_argument('metrics',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();d=json.loads(a.metrics.read_text());V=d['vocab'];R=d['rows'];assert a.native.stat().st_size==a.candidate.stat().st_size==R*V*2;ties=[];misses=[];unique_equal=strict=0;native_winners_all=True
with a.native.open('rb') as nf,a.candidate.open('rb') as cf:
 def score(f,row,token):
  f.seek((row*V+token)*2);u=struct.unpack('<H',f.read(2))[0];return struct.unpack('<f',struct.pack('<I',u<<16))[0]
 for r in d['row_metrics']:
  row=r['row'];n=r['native_top2'];c=r['candidate_top2'];nv=[score(nf,row,t) for t in n];cv=[score(cf,row,t) for t in c];nt=nv[0]==nv[1];ct=cv[0]==cv[1];same=n[0]==c[0];native_still_max=score(cf,row,n[0])==cv[0];native_winners_all &= native_still_max
  if not nt and not ct:unique_equal+=same;strict+=not same
  item={'row':row,'native_top2':n,'native_top2_logits':nv,'candidate_top2':c,'candidate_top2_logits':cv,'native_top_tie':nt,'candidate_top_tie':ct,'native_winner_remains_candidate_maximum':native_still_max}
  if nt or ct:ties.append(item)
  if not same:misses.append(item)
kl=[r['KL_native_candidate'] for r in d['row_metrics']];out={'rows':R,'decoder_top1_agreement':d['top1_agreement'],'unique_equal_top1_rows':unique_equal,'strict_disagreement_when_both_unique':strict,'rows_with_either_top_tie':ties,'decoder_mismatches':misses,'all_native_winners_remain_candidate_maxima':native_winners_all,'KL_native_candidate_summary':{'median':statistics.median(kl),'mean':statistics.mean(kl),'above_0.01':sum(x>0.01 for x in kl),'above_0.1':sum(x>0.1 for x in kl)},'row0_probabilities':{'native':d['row_metrics'][0]['native_top1_probability'],'candidate':d['row_metrics'][0]['candidate_top1_probability']},'qualification':'Tie annotations do not erase the deterministic decoder changes or the free-greedy divergence.'};a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
