"""Reconstruct the last ordered BPE merge of each token in the packed-data tokenizer."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import tarfile


class EncodingState:
    pass


class EncodingMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) != ('tiktoken.core', 'Encoding'):
            raise pickle.UnpicklingError('Unexpected tokenizer metadata class')
        return EncodingState


def parents(piece, ranks):
    if len(piece) == 1:
        return [-1, -1]
    parts = [bytes([b]) for b in piece]
    while len(parts) > 2:
        rank, i = min((ranks.get(a + b, len(ranks)), i)
                      for i, (a, b) in enumerate(zip(parts, parts[1:])))
        if rank >= ranks[piece]:
            raise ValueError(f'Cannot reconstruct merge at rank {ranks[piece]}')
        parts[i:i+2] = [parts[i] + parts[i+1]]
    result = [ranks[part] for part in parts]
    assert max(result) < ranks[piece]
    return result


def build(archive):
    with tarfile.open(archive) as tar:
        metadata = json.load(tar.extractfile('tokenizer-provenance.json'))
        enc = EncodingMetadata(tar.extractfile('tokenizer/tokenizer.pkl')).load()
    ranks = enc.mergeable_ranks
    vocab = metadata['vocab_size']
    assert set(ranks.values()) | set(enc.special_tokens.values()) == set(range(vocab))
    rows = [[-1, -1] for _ in range(vocab)]
    for piece, rank in ranks.items():
        rows[rank] = parents(piece, ranks)
    return dict(tokenizer_run=metadata['run_id'], dataset_revision=metadata['revision'],
                vocabulary_size=vocab, family_parents=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer_archive', type=Path)
    args = parser.parse_args()
    data = build(args.tokenizer_archive)
    output = Path(__file__).with_name('families.json.gz')
    output.write_bytes(gzip.compress(json.dumps(data,separators=(',', ':')).encode(),mtime=0))
    print(data['vocabulary_size'], sum(min(row)>=0 for row in data['family_parents']), output.stat().st_size)
