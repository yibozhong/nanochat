"""Read live expiry writes locally and publish only the persistent state in K and V."""
from nanochat.gpt import norm
from nanochat.writer_expiry import permanent_read


def attention_inputs(state, local, query_fraction=1., kv_fraction=0.):
    public = permanent_read(state)

    def read(fraction):
        if fraction == 1.:
            return norm(local)
        if fraction == 0.:
            return norm(public)
        return norm(public.float().lerp(local.float(), fraction).to(local.dtype))

    return read(query_fraction), read(kv_fraction)
