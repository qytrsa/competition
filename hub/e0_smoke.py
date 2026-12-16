"""Local ONNX smoke test. Only --run uploads; only --share shares."""
import argparse,json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,TensorProto as T
from onnx.reference import ReferenceEvaluator
p=argparse.ArgumentParser()
p.add_argument('--run',action='store_true')
p.add_argument('--share',action='store_true')
p.add_argument('--name',default='e00_smoke_dual_s0')
args=p.parse_args()
if not args.name or Path(args.name).name != args.name or args.name in ('.','..'): p.error('invalid run name')
if args.share and not args.run:p.error('--share requires --run')
out=Path(__file__).resolve().parents[1]/'runs'/args.name/'exports'
out.parent.mkdir(parents=True,exist_ok=False)
out.mkdir()
paths=[]
for side in ['query','gallery']:
 inputs=[H.make_tensor_value_info('image',T.FLOAT,[1,3,512,512])]
 feed={'image':np.full((1,3,512,512),0.5,np.float32)}
 nodes=[H.make_node('GlobalAveragePool',['image'],['avg']),H.make_node('Flatten',['avg'],['rgb'])]
 names=['rgb']
 if side=='query':
  inputs.append(H.make_tensor_value_info('text',T.INT32,[1,77]))
  feed['text']=np.ones((1,77),np.int32)
  nodes.extend([H.make_node('Cast',['text'],['tf'],to=T.FLOAT),H.make_node('ReduceMean',['tf'],['mean'],axes=[1],keepdims=1)])
  names.append('mean')
 else:names.append('rgb')
 nodes.append(H.make_node('Concat',names,['features'],axis=1))
 n=4 if side=='query' else 6
 w=onnx.numpy_helper.from_array(np.random.default_rng(0).normal(size=(n,64)).astype('float32'),'w')
 nodes.append(H.make_node('MatMul',['features','w'],['embedding']))
 model=H.make_model(H.make_graph(nodes,side,inputs,[H.make_tensor_value_info('embedding',T.FLOAT,[1,64])],[w]),opset_imports=[H.make_opsetid('',17)],ir_version=8)
 onnx.checker.check_model(model)
 y=ReferenceEvaluator(model).run(None,feed)[0]
 assert y.shape==(1,64) and np.isfinite(y).all()
 path=out/(side+'.onnx');onnx.save(model,path);paths.append(path)
 print(side,'local OK',y.shape)
if args.run:
 import qai_hub as hub
 devices=[d for d in hub.get_devices() if 'VENTUNO Q' in d.name.upper()]
 if len(devices)!=1:raise SystemExit('Confirm device: '+str([d.name for d in devices]))
 device=devices[0];print(device.name)
 jobs=[]
 for path in paths:
  job=hub.submit_compile_job(model=str(path),device=device,name='E0_smoke_'+path.stem)
  print(job);jobs.append(job)
  if not job.wait().success:raise RuntimeError(str(job))
  profile=hub.submit_profile_job(model=job.get_target_model(),device=device)
  print(profile)
  if not profile.wait().success:raise RuntimeError(str(profile))
  profile.download_profile(str(out/(path.stem+'_profile.json')))
 if args.share:
  for job in jobs:
   job.modify_sharing(add_emails=['lowpowervision@gmail.com'])
   print(job.get_sharing())
