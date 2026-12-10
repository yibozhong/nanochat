"""Pick launch geometry with a fixed, model-sized local workload; the end-to-end gate measures separately."""
import json
from pathlib import Path
import sys

import torch
import triton
from nanochat.learned_expiry_kernel import _fused_backward, _fused_forward


def main(path):
    source=json.loads(Path('../source.json').read_text())
    gpu=torch.cuda.get_device_name()
    if path.exists():
        saved=json.loads(path.read_text())
        if (saved['gpu'],saved['commit'],saved['mode'])==(gpu,source['commit'],source['expiry_duration']):
            return
    torch.manual_seed(42)
    rows, groups, width, sites = 32768, 8, 64, 16
    token=source['expiry_duration']=='token'
    d=groups*width
    def tensor(*shape, dtype=torch.float32):
        return torch.randn(*shape,device='cuda',dtype=dtype)
    u,v,n,gv,gn,gq=(tensor(rows,d,dtype=torch.bfloat16) for _ in range(6))
    l,gl=(tensor(rows,d) for _ in range(2))
    w,clock,gains=tensor(groups,2,width+1),tensor(d+1 if token else 1)*.5,tensor(2,d)
    slots=tuple(torch.zeros_like(l) for _ in range(8))
    y,near,q,dv,dn,du=(torch.empty_like(u) for _ in range(6))
    later,dl,ddue=(torch.empty_like(l) for _ in range(3))
    trials=[]
    for t,warps in [(1,1),(2,1),(4,1),(4,2),(8,2),(8,4),(16,4),(16,8)]:
        blocks=triton.cdiv(rows,t)
        partial=w.new_empty((blocks,w.numel()+clock.numel()+gains.numel()))
        def forward():
            _fused_forward[(blocks,)](v,n,l,u,w,clock,gains,slots,y,near,later,q,rows,groups,width,
                                      sites,token,False,t,num_warps=warps,enable_fp_fusion=False)
        def backward():
            _fused_backward[(blocks,)](u,w,clock,gains,n,l,gv,gn,gl,gq,slots[1:],dv,dn,dl,du,ddue,partial,
                                       rows,groups,width,sites,token,False,True,True,True,True,t,
                                       num_warps=warps,enable_fp_fusion=False)
            return partial.sum(0)
        forward();backward()
        ms=[triton.testing.do_bench(fn,warmup=15,rep=50,return_mode='median') for fn in (forward,backward)]
        trials.append(dict(tile=t,warps=warps,forward_ms=ms[0],backward_ms=ms[1]))
    best=[min(trials,key=lambda r:r[metric]) for metric in ('forward_ms','backward_ms')]
    selected=[x[key] for x in best for key in ('tile','warps')]
    record=dict(gpu=gpu,commit=source['commit'],mode=source['expiry_duration'],selected=selected,trials=trials)
    path.write_text(json.dumps(record,indent=2)+'\n')
    print('DURATION_KERNEL_TILES',selected,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
