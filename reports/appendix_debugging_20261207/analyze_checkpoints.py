import json
from pathlib import Path
import sys
import numpy as np
import torch
import timm

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
torch.set_num_threads(2)
rows=json.loads((ROOT/'validation/results_20261207/comparison_summary.json').read_text())['results']
result={'checkpoint_diagnostics':{},'pretrained_image_backbone':timm.get_pretrained_cfg('resnet50').to_dict()}
for row in rows:
    folder=Path(row['run_directory'])
    state=torch.load(folder/'checkpoint_30.pth',map_location='cpu',weights_only=True,mmap=True)['model']
    d={'group':row['group'],'selected_weight_statistics':{}}
    for key in ['vision_proj.weight','vision_proj.bias','text_proj.weight','text_proj.bias',
                'visual_encoder.conv1.weight','text_encoder.embeddings.word_embeddings.weight']:
        x=state[key].float()
        item={'norm':x.norm().item(),'rms':x.square().mean().sqrt().item(),'finite':bool(torch.isfinite(x).all())}
        if key in ['vision_proj.weight','text_proj.weight']:
            values=torch.linalg.svdvals(x)
            energy=values.square();p=energy/energy.sum().clamp_min(1e-30)
            item['top_singular_energy_fraction']=p[0].item()
            item['weight_effective_rank']=torch.exp(-(p*p.clamp_min(1e-30).log()).sum()).item()
        d['selected_weight_statistics'][key]=item
    del state
    if row['loss']=='isogclr_new':
        full=torch.load(folder/'resume_latest.pth',map_location='cpu',weights_only=False,mmap=True)
        tau_stats={}
        for key in ['tau_I','tau_T']:
            x=full['criterion_tensors'][key][:100000].float()
            hist,bins=np.histogram(np.clip(x.numpy().astype(np.float64),.005,.05),bins=np.linspace(.005,.05,46))
            assert int(hist.sum())==len(x)
            tau_stats[key]={'mean':x.mean().item(),'std':x.std(unbiased=False).item(),'min':x.min().item(),
                'max':x.max().item(),'median':x.median().item(),
                'fraction_at_lower_bound':torch.isclose(x,torch.tensor(.005),atol=1e-8,rtol=0).float().mean().item(),
                'fraction_at_upper_bound':torch.isclose(x,torch.tensor(.05),atol=1e-8,rtol=0).float().mean().item(),
                'hist_counts':hist.tolist(),'hist_edges':bins.tolist()}
        d['temperature_statistics']=tau_stats
        del full
    result['checkpoint_diagnostics'][folder.name]=d
    print(folder.name,'text embedding norm',d['selected_weight_statistics']['text_encoder.embeddings.word_embeddings.weight']['norm'],
          'tau', {k:{a:v[a] for a in ['mean','std','fraction_at_lower_bound','fraction_at_upper_bound']} for k,v in d.get('temperature_statistics',{}).items()},flush=True)
(OUT/'checkpoint_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
print('CHECKPOINT ANALYSIS COMPLETE',flush=True)
