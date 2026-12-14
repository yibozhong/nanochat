"""Count document boundaries and available FW history in the small packed2K gate archive."""

import csv
import struct
import sys
import tarfile
from statistics import median


LENGTH, CHUNK = 2048, 256
BOS = 32768 - 9  # first special token in the native 32K vocabulary
ROW = struct.Struct(f"<{LENGTH + 1}H")


def summarize(stream, rows):
    first_lengths = []
    documents = targets = foreign_only = mixed = 0
    for _ in range(rows):
        ids = ROW.unpack(stream.read(ROW.size))
        if ids[0] != BOS:
            raise ValueError("Expected a BOS-aligned 2K row")
        starts = [i for i, token in enumerate(ids) if token == BOS]
        ends = starts[1:] + [len(ids)]
        first_lengths.append(ends[0])
        documents += len(starts)
        for start, end in zip(starts, ends):
            # Body labels are at [start+1, end). The first chunk sees no writes.
            left = max(start + 1, CHUNK + 1)
            targets += max(0, end - left)
            if start == 0:
                continue
            # At label j the last written label is floor((j-1)/C)*C.
            # A write ending at BOS itself contains no body from this document.
            first_with_body = (start // CHUNK + 1) * CHUNK + 1
            foreign_only += max(0, min(end, first_with_body) - left)
            mixed += max(0, end - first_with_body)
    return dict(rows=rows, bos_count=documents, first_span_median=median(first_lengths),
                body_targets_after_chunk1=targets, previous_docs_only=foreign_only,
                previous_and_current=mixed, first_doc_only=targets - foreign_only - mixed)


def main(archive):
    with tarfile.open(archive) as tar:
        for split, rows in (("train", 2048), ("dev", 64), ("test", 1024)):
            with tar.extractfile(f"data/{split}.bin") as stream:
                result = summarize(stream, rows)
            if split == "train":
                writer = csv.DictWriter(sys.stdout, ["split", *result], lineterminator="\n")
                writer.writeheader()
            writer.writerow(dict(split=split, **result))


if __name__ == "__main__":
    main(sys.argv[1])
