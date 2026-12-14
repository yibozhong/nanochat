"""Summarize domain_eval.py outputs from a worker results.tar, without torch."""
import csv
import json
import math
import statistics
import sys
import tarfile
from pathlib import Path


def stats(values, paired=False):
    if paired:
        # Each exchange uses two documents twice. Treat the pair as one unit.
        assert len(values) == 256
        values = [(a + b) / 2 for a, b in zip(values[::2], values[1::2])]
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def save(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            assert len(row) == len(header.split())
            writer.writerow([f"{v:.8f}" if isinstance(v, float) else v for v in row])


def summarize(archive, output):
    output.mkdir(exist_ok=True, parents=True)
    domains, prefixes = [], []
    with tarfile.open(archive) as tar:
        def read(name):
            return json.load(tar.extractfile(f"results/{name}.json"))

        summary = read("summary")
        refs = read("selection")["documents"]
        docs = [tuple(x) for g in ("long", "math") for x in refs[g]]
        docs += [tuple(x) for row in refs["short"] for x in row]
        assert len(set(docs)) == len(docs) and min(g for g, _ in docs) >= 5
        assert sorted(read("pairs")) == sorted(refs["long"])
        for run in ("e3f5f269", "483a37a4"):
            rows = {}
            for group, info in summary["runs"][run].items():
                data = rows[group] = read(f"{run}-{group}")
                assert len(data) == info["rows"]
                assert sum(r["targets"] for r in data) == info["targets"]
                assert all(abs(r["off"] - r["on"] - r["write_gain"]) < 1e-9 for r in data)
                for key in data[0]:
                    if key != "targets":
                        assert abs(statistics.mean(r[key] for r in data) - info[key]["mean"]) < 1e-9
            for group in ("long", "short", "math", "python"):
                data = rows[group]
                base = read(f"483a37a4-{group}")
                assert [r["targets"] for r in data] == [r["targets"] for r in base]
                net = [b["vanilla"] - r["on"] for b, r in zip(base, data)]
                domains.append([run, group, len(data), sum(r["targets"] for r in data),
                                statistics.mean(b["vanilla"] for b in base),
                                statistics.mean(r["on"] for r in data),
                                statistics.mean(r["off"] for r in data),
                                *stats([r["write_gain"] for r in data]), *stats(net)])
            same, switched = rows["same"], rows["switched"]
            assert len(same) == len(switched) == 256
            assert all(r["targets"] == 1024 for r in same + switched)
            delta = [{k: a[k] - b[k] for k in a} for a, b in zip(same, switched)]
            for group, data in (("same", same), ("switched", switched), ("same_minus_switched", delta)):
                fields = [run, group, len(data) // 2]
                fields.extend(statistics.mean(r[k] for r in data) for k in ("on", "off", "reset"))
                for key in ("write_gain", "carry_gain", "first_chunk_carry"):
                    fields.extend(stats([r[key] for r in data], paired=True))
                prefixes.append(fields)
    save(output / "domain-ce.csv",
         "run group rows body_targets vanilla_ce online_ce no_write_ce write_gain write_se "
         "gain_vs_vanilla gain_vs_vanilla_se", domains)
    save(output / "prefix-ce.csv",
         "run prefix pairs online_ce no_write_ce reset_ce write_gain write_se "
         "carry_gain carry_se first_chunk_carry first_chunk_se", prefixes)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
