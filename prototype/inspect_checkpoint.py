"""Read-only inspection of trusted checkpoint files; never unpickle arbitrary objects."""
import argparse, hashlib, json
from pathlib import Path
import torch

p=argparse.ArgumentParser()
p.add_argument('checkpoint',type=Path)
a=p.parse_args()
c=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
if not isinstance(c,dict) or not isinstance(c.get('actor'),dict):
    raise ValueError('Expected checkpoint dictionary with actor state_dict')
report={'file':a.checkpoint.name,'sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        'metadata':{k:v for k,v in c.items() if k!='actor' and isinstance(v,(str,int,float,bool,list,tuple,type(None)))},'actor':{}}
for k,v in c['actor'].items():
    if not isinstance(v,torch.Tensor):
        raise TypeError(f'{k}: expected tensor')
    report['actor'][k]={'shape':list(v.shape),'dtype':str(v.dtype),'finite':bool(torch.isfinite(v).all()),'numel':v.numel()}
report['parameters']=sum(x['numel'] for x in report['actor'].values())
print(json.dumps(report,ensure_ascii=False,indent=2,default=str))
