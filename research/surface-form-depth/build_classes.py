"""Build the spelling classes of the frozen RustBPE tokenizer for this experiment."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import pickle
import tarfile


class EncodingState:
    pass


class EncodingMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('tiktoken.core', 'Encoding'):
            return EncodingState
        raise pickle.UnpicklingError('Unexpected tokenizer metadata class')


def build(archive):
    with tarfile.open(archive) as tar:
        meta = json.load(tar.extractfile('tokenizer-provenance.json'))
        encoding = EncodingMetadata(tar.extractfile('tokenizer/tokenizer.pkl')).load()
    ranks = encoding.mergeable_ranks
    ids = set(ranks.values()) | set(encoding.special_tokens.values())
    if ids != set(range(meta['vocab_size'])) or len(ranks) + len(encoding.special_tokens) != len(ids):
        raise ValueError('Expected disjoint ordinary and special token IDs covering the vocabulary')
    grouped = defaultdict(list)
    for piece, token_id in ranks.items():
        word = piece.removeprefix(b' ')
        if word.isalpha():  # bytes.isalpha accepts only ASCII letters.
            grouped[word.lower()].append(token_id)
    classes = sorted(sorted(members) for members in grouped.values() if len(members) > 1)
    return dict(tokenizer_run=meta['run_id'], dataset_revision=meta['revision'],
                vocab_size=meta['vocab_size'], classes=classes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer_archive', type=Path)
    args = parser.parse_args()
    metadata = build(args.tokenizer_archive)
    dest = Path(__file__).with_name('classes.json.gz')
    dest.write_bytes(gzip.compress(json.dumps(metadata, separators=(',', ':')).encode(), mtime=0))
    print(metadata['tokenizer_run'], len(metadata['classes']), sum(map(len, metadata['classes'])), dest.stat().st_size)
