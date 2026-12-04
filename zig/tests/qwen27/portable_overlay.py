"""Generate a disposable test-only source snapshot with all candidate math on.

The tracked checkout and serving targets are not edited. Build only
`tf-qwen27-run` from the generated snapshot, into a separate --prefix.
"""
import argparse,pathlib,json,subprocess,tarfile,io,re,struct,hashlib,difflib
p=argparse.ArgumentParser();p.add_argument('repo',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);p.add_argument('frequencies',type=pathlib.Path);p.add_argument('--family',choices=['all','rne','exp-log','trig','exp2'],default='all');a=p.parse_args();R=a.repo.resolve();O=a.output.resolve();assert not O.exists(),'output must be a new test artifact directory';O.mkdir(parents=True)
commit=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip();archive=subprocess.check_output(['git','-C',str(R),'archive',commit]);tarfile.open(fileobj=io.BytesIO(archive)).extractall(O,filter='data');T=R/'zig/tests/qwen27';coeff=[int(v,16) for v in re.findall(r'0x[0-9a-f]+',(T/'portable_exp2.h').read_text().split('inline float from_bits')[0])];assert len(coeff)==11
exp='inline float tf_portable_exp2(float x){if(isnan(x))return as_type<float>(0x7fc00000u);if(x < -126.0f)return 0.0f;if(x >=128.0f)return as_type<float>(0x7f800000u);float n=floor(x),r=x-n,p=as_type<float>('+str(coeff[10])+'u);'
for c in reversed(coeff[:10]):exp+='p=fma(p,r,as_type<float>('+str(c)+'u));'
exp+='return p*as_type<float>(uint(int(n)+127)<<23);}\n'
def raw(n):return re.search(r'R"METAL\((.*?)\)METAL"',(T/n).read_text(),re.S).group(1)
freq=struct.unpack('<32I',a.frequencies.read_bytes());freqsrc='inline float tf_q27_frequency(uint d){const uint bits[32]={'+','.join(str(v)+'u' for v in freq)+'};return as_type<float>(bits[d]);}\n'
head='#include <metal_stdlib>\nusing namespace metal;\n#ifndef TF_Q27_TEST_PORTABLE_MATH\n#define TF_Q27_TEST_PORTABLE_MATH 1\n'+exp+raw('portable_trig.h')+raw('portable_log.h')+'inline float tf_portable_exp(float x){return tf_portable_exp2(x*1.4426950408889634074f);}\n'+freqsrc+'#endif\n';changes=[]
def edit(name,replacements):
 f=O/name;before=f.read_text();after=before;counts={}
 for old,new in replacements:
  counts[old]=after.count(old);assert counts[old]>0,(name,old);after=after.replace(old,new)
 after=head+after;f.write_text(after);changes.append({'path':name,'sha256_before':hashlib.sha256(before.encode()).hexdigest(),'sha256_after':hashlib.sha256(after.encode()).hexdigest(),'replacements':counts,'diff':''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='original/'+name,tofile='candidate/'+name))})
if a.family in ['all','rne']:
 for n in ['norm_input','norm_xs','norm_steer']:edit('zig/kernels/metal/qwen27/'+n+'.metal',[('metal::rsqrt(','precise::rsqrt(')])
if a.family in ['all','rne','exp-log']:
 replacements=[]
 if a.family in ['all','rne']:replacements.append(('metal::rsqrt(','precise::rsqrt('))
 if a.family in ['all','exp-log']:replacements += [('metal::exp(','tf_portable_exp('),('metal::log(','tf_portable_log(')]
 for n in ['deltanet','deltanet_slots']:edit('zig/kernels/metal/core/'+n+'.metal',replacements)
if a.family in ['all','trig']:edit('zig/kernels/metal/qwen27/glue.metal',[('pow(a.theta, -float(d) / float(pairs))','tf_q27_frequency(d)'),('cos(angle)','tf_trig(angle,1)'),('sin(angle)','tf_trig(angle,0)')])
if a.family in ['all','exp2']:
 for n in ['attention_prompt','attention_prompt_sg']:edit('zig/kernels/metal/qwen27/'+n+'.metal',[('fast::exp2(','tf_portable_exp2(')])
manifest={'scope':'TEST SOURCE OVERLAY ONLY; tracked source and serving binaries unchanged. Build only tf-qwen27-run into separate prefix.','base_commit':commit,'family':a.family,'frequency_sha256':hashlib.sha256(a.frequencies.read_bytes()).hexdigest(),'domain':'Same 4096 text positions, theta1e7, rotary64/head256 as qualified cases. All layers use candidate definitions for these operator families.','changes':changes};(O/'PORTABLE_TEST_OVERLAY.json').write_text(json.dumps(manifest,indent=2));print('Generated',O,'with',len(changes),'reviewable Metal-only transformations')
