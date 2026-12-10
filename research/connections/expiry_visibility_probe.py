"""Compare source KV and local query attenuation on the trained horizon-read checkpoint."""
from dataclasses import replace
import json
import math
import shutil
from pathlib import Path
import sys
import tarfile
import tempfile

import torch

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, build_connection_model
from nanochat.packed_training import PackedData, evaluate, json_write


def main(output):
    source = json.loads(Path('source.json').read_text())
    archive = Path('..') / source['probe_checkpoint'].split('/')[-1]
    with tempfile.TemporaryDirectory(dir='..') as scratch:
        with tarfile.open(archive) as bundle:
            member = bundle.getmember('checkpoints/latest.pt')
            assert member.isfile()
            local = Path(scratch)/'parent.pt'
            with bundle.extractfile(member) as source_file, local.open('wb') as dest:
                shutil.copyfileobj(source_file, dest)
        ck = torch.load(local, map_location='cpu', weights_only=False)
    assert ck['run_id'] == source['expiry_horizon_control'] == '1c26e3e8' and ck['step'] == 30518
    cfg = ConnectionConfig.from_checkpoint(ck['config'])
    assert cfg.expiry_horizon_read and not cfg.frame_transport and not cfg.vanilla_value_embeddings
    configure_attention('fa2')
    model = build_connection_model(replace(cfg, expiry_private_kv=True)).prepare()
    model.load_state_dict(ck['model'], strict=True)
    del ck
    data = PackedData('../data')
    results = []
    for q, kv in ((1., 1.), (1., .5), (1., 0.), (.5, 1.), (0., 1.)):
        for block in model.blocks:
            block.expiry_query_fraction = q
            block.expiry_kv_fraction = kv
        ce, tokens = evaluate(model, data, microbatch=16)
        assert math.isfinite(ce) and tokens == 131072
        results.append(dict(q=q, kv=kv, ce=ce, delta=ce-results[0]['ce'] if results else 0.))
    report = dict(parent=source['expiry_horizon_control'], step=30518, tokens=tokens, points=results,
                  baseline_compiled_ce=3.228449, execution='eager, all interventions matched')
    assert abs(results[0]['ce']-report['baseline_compiled_ce']) < .01
    json_write(output, report)
    print('FROZEN_HORIZON_VISIBILITY', json.dumps(report), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
