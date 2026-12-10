"""Same-weight paired 131072-token dev comparison; isolated from training and W&B."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import torch
from nanochat.connection_model import ConnectionConfig,build_connection_model
from nanochat.connection_experiment import configure_attention
from nanochat.packed_training import PackedData,json_write


@torch.no_grad()
def main(out):
    source=json.loads(Path('../source.json').read_text())
    archive=Path('..')/source['screen_parent_archive'].split('/')[-1]
    with tempfile.TemporaryDirectory(dir='..') as tmp:
        local=Path(tmp)/'parent.pt'
        with tarfile.open(archive) as ar, ar.extractfile('checkpoints/latest.pt') as inp, local.open('wb') as dest:
            shutil.copyfileobj(inp,dest)
        ck=torch.load(local,map_location='cpu',weights_only=False)
    assert ck['run_id']==source['parent_frame_expiry']=='d4dd9ef0' and ck['step']==30518
    cfg=ConnectionConfig.from_checkpoint(ck['config'])
    assert cfg.frame_transport and cfg.writer_expiry and cfg.expiry_horizon_read
    configure_attention('fa2')
    model=build_connection_model(replace(cfg,frame_message_transport=True)).prepare().eval()
    model.load_state_dict(ck['model'],strict=True)
    del ck
    data=PackedData('../data')
    assert len(data.arrays['dev'])==64 and cfg.sequence_length==2048
    points={}
    for frac in (0.,.125,-.125,.25,-.25):
        for b in model.blocks:
            b.message_rotation=frac
        batch=[]
        for start in range(0,64,8):
            x,y=data.batch('dev',start,8)
            batch.append(float(model(x,y).item()))
        assert all(map(math.isfinite,batch))
        points[frac]=[sum(batch[:4])/4,sum(batch[4:])/4]
    assert abs(sum(points[0.])/2-3.2105878591537476)<.01
    passed=all(points[f][i]<min(points[0.][i],points[-f][i]) for f in (.125,.25) for i in (0,1))
    rows=[dict(fraction=f,mean_ce=sum(ce)/2,half_ce=ce) for f,ce in points.items()]
    result=dict(run_id=source['run_id'],parent=source['parent_frame_expiry'],step=30518,tokens=131072,
                gpu=torch.cuda.get_device_name(),points=rows,passed=passed)
    json_write(out,result)
    print('FRAME_MESSAGE_SCREEN',json.dumps(result),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
