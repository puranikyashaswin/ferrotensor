"""Runs DataTrove 0.11.0 next to `ferrotensor data` and prints every place where they differ.

Needs Python 3.14 with datatrove==0.11.0, spacy==3.8.21, xxhash==3.8.2, numpy==2.6.0,
orjson==3.13.0 and tokenizers==1.0.1 (the versions the comparison was made with). Each tool reads the same rows and
normalises them with the same setting: for rows of a prompt and a response only the whitespace
step of `simplify_text`, for documents `TextNormConfig(norm_numbers=False)`.

    python -I scripts/data_vs_datatrove.py run BIN WORK FILE...  # both tools on FILE..., then every difference
    python -I scripts/data_vs_datatrove.py time BIN WORK RUNS TASKS FILE...  # wall time and peak memory, in turns
    python -I scripts/data_vs_datatrove.py measure COMMAND...   # wall time and peak memory of one command
    python -I scripts/data_vs_datatrove.py words FILE OUT.jsonl   # spaCy's words of each row, for the Rust test
    python -I scripts/data_vs_datatrove.py words-fuzz N SEED OUT.jsonl   # the same for N random hard strings

`run` calls BIN (the `ferrotensor` binary) as `ferrotensor data FILE... --out WORK/ferrotensor
--eval-fraction 0`, and DataTrove on the rows that Ferrotensor's rules let through (invalid
rows out, applied again here): ExactDedupSignature, ExactFindDedups and ExactDedupFilter with
`simplify_text` as the content getter, then the MinHash stages with MinhashConfig() and the
same TextNormConfig, one task each. For rows of a prompt and a response, the pairs that stage 2
finds are kept only when DataTrove's signatures of the two responses share a band, as
`ferrotensor data` does, before stage 3 joins them. It prints the counts, then every exact and near
cluster that is not the same in both, with the row each tool keeps, and exits with 1 if any.
"""

import collections
import json
import os
import struct
import subprocess
import sys
import unicodedata

import xxhash

from datatrove.utils.text import TextNormConfig, simplify_text
from datatrove.utils.word_tokenizers import load_word_tokenizer

ROWS = TextNormConfig(lowercase=False, remove_punctuation=False, norm_unicode_diacritics=False, norm_numbers=False)
DOCUMENTS = TextNormConfig(norm_numbers=False)


def row_text(record):
    """The text a row is judged on, as `ferrotensor data` builds it, or None for a document."""
    if "messages" in record:
        turns = [m for m in record["messages"] if m.get("role") != "system"]
        return turns[0]["content"] + "\n" + turns[1]["content"]
    if "prompt" in record:
        return record["prompt"] + "\n" + record["response"]
    if "instruction" in record:
        extra = record.get("input") or ""
        prompt = record["instruction"] + ("\n\n" + extra if extra.strip() else "")
        return prompt + "\n" + record["output"]
    return None


def texts(path):
    """(kind, text) of every record of a .json array, .jsonl or .txt file."""
    if path.endswith(".txt"):
        for line in open(path, encoding="utf-8"):
            yield "documents", line.rstrip("\n")
        return
    records = json.load(open(path, encoding="utf-8")) if path.endswith(".json") else map(json.loads, open(path, encoding="utf-8"))
    for record in records:
        text = row_text(record)
        yield ("rows", text) if text is not None else ("documents", record["text"])


def broken(text):
    return any(c == "\ufffd" or (unicodedata.category(c) == "Cc" and c not in "\t\n\r\x0c") for c in text)


def record_of(value, kind):
    """The text of a usable record, or None: `ferrotensor data`'s rules, written again."""
    if not isinstance(value, dict):
        return None
    text_or_none = lambda k: value.get(k) if isinstance(value.get(k), str) else None
    wrong = lambda k: value.get(k) is not None and not isinstance(value.get(k), str)
    system = None
    if value.get("messages") is not None:
        turns = value["messages"]
        if not isinstance(turns, list) or not all(
            isinstance(t, dict) and isinstance(t.get("role"), str) and isinstance(t.get("content"), str) for t in turns
        ):
            return None
        if turns and turns[0]["role"] == "system":
            system, turns = turns[0]["content"], turns[1:]
        if [t["role"] for t in turns] != ["user", "assistant"]:
            return None
        parts, row_kind = [turns[0]["content"], turns[1]["content"]], "rows"
    else:
        if wrong("system"):
            return None
        system = text_or_none("system")
        if value.get("prompt") is not None or value.get("response") is not None:
            if wrong("prompt") or wrong("response") or value.get("prompt") is None or value.get("response") is None:
                return None
            parts, row_kind = [value["prompt"], value["response"]], "rows"
        elif value.get("instruction") is not None or value.get("output") is not None:
            if any(wrong(k) for k in ("instruction", "output", "input")) or None in (value.get("instruction"), value.get("output")):
                return None
            if not value["instruction"].strip():
                return None
            extra = value.get("input") or ""
            parts, row_kind = [value["instruction"] + ("\n\n" + extra if extra.strip() else ""), value["output"]], "rows"
        elif value.get("text") is not None:
            if wrong("text"):
                return None
            parts, row_kind, system = [value["text"]], "documents", None
        else:
            return None
    if row_kind != kind or any(not p.strip() for p in parts):
        return None
    if any(broken(p) for p in parts + ([system] if system is not None else [])):
        return None
    # Return (full text, prompt or None, response) so exact dedup keeps the prompt/response border.
    if row_kind == "rows":
        return "\n".join(parts), parts[0], parts[1]
    return parts[0], None, parts[0]


def usable(paths, kind, min_chars, max_chars):
    """(id, text, prompt, near text) of each row that `ferrotensor data` keeps before deduplication."""
    for path in paths:
        if path.endswith(".json"):
            raw = open(path, "rb").read().removeprefix(b"\xef\xbb\xbf")
            if not raw.strip():
                continue
            items = [(f"{path}:#{i}", v) for i, v in enumerate(json.loads(raw), 1)]
        else:
            items = []
            with open(path, "rb") as f:
                for number, line in enumerate(f, 1):
                    if number == 1:
                        line = line.removeprefix(b"\xef\xbb\xbf")
                    line = line.removesuffix(b"\n").removesuffix(b"\r")
                    if not line.strip(b" \t\n\r\x0b\x0c"):
                        continue
                    try:
                        text = line.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    if path.endswith(".txt"):
                        items.append((f"{path}:{number}", {"text": text}))
                        continue
                    try:
                        items.append((f"{path}:{number}", json.loads(text)))
                    except ValueError:
                        continue
        for row_id, value in items:
            found = record_of(value, kind)
            if found is None:
                continue
            text, prompt, near = found
            if (min_chars is not None and len(text) < min_chars) or (max_chars is not None and len(text) > max_chars):
                continue
            yield row_id, text, prompt, near


def ferrotensor_clusters(out):
    """{reason: {kept id: {dropped ids}}} of a `ferrotensor data` output folder."""
    clusters = collections.defaultdict(lambda: collections.defaultdict(set))
    place = lambda d: f"{d['file']}:{d['line']}" if "line" in d else f"{d['file']}:#{d['item']}"
    for line in open(os.path.join(out, "dropped.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if d["reason"] in ("exact_duplicate", "near_duplicate"):
            clusters[d["reason"]][place(d["duplicate_of"])].add(place(d))
    return clusters


def read_u32s(path):
    data = open(path, "rb").read() if os.path.exists(path) else b""
    return struct.unpack(f"<{len(data) // 4}I", data)


def datatrove_clusters(work, rows, cfg):
    """DataTrove's exact and near clusters of `rows`, as {kept id: {dropped ids}}."""
    from datatrove.executor import LocalPipelineExecutor
    from datatrove.pipeline.dedup import (
        ExactDedupConfig, ExactDedupFilter, ExactDedupSignature, ExactFindDedups,
        MinhashConfig, MinhashDedupBuckets, MinhashDedupCluster, MinhashDedupSignature,
    )
    from datatrove.pipeline.readers import JsonlReader
    from datatrove.pipeline.writers import JsonlWriter

    d = lambda *p: os.path.join(work, "datatrove", *p)
    os.makedirs(d("input"), exist_ok=True)
    with open(d("input", "rows.jsonl"), "w", encoding="utf-8") as f:
        for row_id, text, prompt, near in rows:
            f.write(json.dumps({"id": row_id, "text": text, "prompt": prompt, "near": near}, ensure_ascii=False) + "\n")
    def run(stage, steps, tasks=1):
        LocalPipelineExecutor(pipeline=steps, tasks=tasks, workers=1, logging_dir=d("logs", stage)).run()

    def exact_key(doc):
        if cfg is ROWS:
            return simplify_text(doc.metadata["prompt"], cfg) + "\0" + simplify_text(doc.metadata["near"], cfg)
        return simplify_text(doc.text, cfg)

    exact = ExactDedupConfig(content_getter=exact_key)
    run("exact1", [JsonlReader(d("input")), ExactDedupSignature(d("exact_sigs"), config=exact)])
    run("exact2", [ExactFindDedups(d("exact_sigs"), d("exact_dups"), config=exact)])
    run("exact3", [JsonlReader(d("input")), ExactDedupFilter(d("exact_dups"), config=exact), JsonlWriter(d("exact_out"), compression=None, expand_metadata=True)])
    minhash = MinhashConfig(norm_config=cfg)
    signer = MinhashDedupSignature(d("sigs"), config=minhash, language="eng")
    run("minhash1", [JsonlReader(d("exact_out")), signer])
    run("minhash2", [MinhashDedupBuckets(d("sigs"), d("buckets"), config=minhash)], tasks=minhash.num_buckets)
    buckets = d("buckets")
    if cfg is ROWS:
        # A pair of rows counts only when their responses share a band too: the pairs of
        # stage 2 are filtered so, and stage 3 joins what is left.
        responses = []
        for name in sorted(os.listdir(d("exact_out"))):
            for line in open(d("exact_out", name), encoding="utf-8"):
                shingles = signer.get_shingles(json.loads(line)["near"])
                responses.append(signer.get_signature(shingles) if shingles.size else None)
        agree = lambda a, b: responses[a] is not None and responses[b] is not None and any(
            x == y for x, y in zip(responses[a], responses[b])
        )
        buckets = d("buckets_both")
        os.makedirs(buckets, exist_ok=True)
        for name in sorted(os.listdir(d("buckets"))):
            pairs = struct.iter_unpack("<4I", open(d("buckets", name), "rb").read())
            kept = [p for p in pairs if agree(p[1], p[3])]
            with open(os.path.join(buckets, name), "wb") as f:
                f.write(b"".join(struct.pack("<4I", *p) for p in kept))
    run("minhash3", [MinhashDedupCluster(buckets, d("remove"), config=minhash, save_cluster_id=True)])

    # Exact clusters: DataTrove's hash of DataTrove's normalisation; its filter keeps the first.
    exact_groups = collections.defaultdict(list)
    for row_id, text, prompt, near in rows:
        key = (simplify_text(prompt, cfg) + "\0" + simplify_text(near, cfg)) if cfg is ROWS else simplify_text(text, cfg)
        exact_groups[xxhash.xxh64_intdigest(key)].append(row_id)
    exact_clusters = {g[0]: set(g[1:]) for g in exact_groups.values() if len(g) > 1}
    kept_ids = [json.loads(line)["id"] for name in sorted(os.listdir(d("exact_out"))) for line in open(d("exact_out", name), encoding="utf-8")]
    assert kept_ids == [g[0] for g in exact_groups.values()] or set(kept_ids) == {g[0] for g in exact_groups.values()}, "exact filter"
    pairs = read_u32s(d("remove", "000000.clusters"))
    removed = set(read_u32s(d("remove", "000000.remove")))
    members = collections.defaultdict(list)
    for doc, cluster in zip(pairs[::2], pairs[1::2]):
        members[cluster].append(doc)
    near_clusters = {}
    for docs in members.values():
        roots = [x for x in docs if x not in removed]
        assert len(roots) == 1, docs
        near_clusters[kept_ids[roots[0]]] = {kept_ids[x] for x in docs if x != roots[0]}
    return {"exact_duplicate": exact_clusters, "near_duplicate": near_clusters}


def run(binary, work, *paths):
    out = os.path.join(work, "ferrotensor")
    report = json.loads(subprocess.run([binary, "data", *paths, "--out", out, "--eval-fraction", "0", "--json"], check=True, capture_output=True, text=True).stdout)
    kind = report["kind"]
    rows = list(usable(paths, kind, report["settings"]["min_chars"], report["settings"]["max_chars"]))
    ours = ferrotensor_clusters(out)
    theirs = datatrove_clusters(work, rows, ROWS if kind == "rows" else DOCUMENTS)
    texts = {row_id: text for row_id, text, _, _ in rows}
    from importlib.metadata import version

    short = lambda row_id: os.path.basename(row_id)
    line = lambda row_id: int(row_id.rsplit(":", 1)[1].lstrip("#"))
    with open(os.path.join(work, "datatrove_clusters.json"), "w", encoding="utf-8") as f:
        json.dump({
            "made_by": f"datatrove {version('datatrove')}, spacy {version('spacy')}, numpy {version('numpy')}",
            "kind": kind,
            **{reason: sorted([short(k), sorted(map(short, v), key=line)] for k, v in theirs[reason].items()) for reason in theirs},
        }, f, indent=1)
    print(f"{kind}: {report['rows_read']} read, {len(rows)} usable here and "
          f"{report['rows_read'] - report['invalid'] - report['dropped_length']} in Ferrotensor")
    differ = 0
    for reason in ("exact_duplicate", "near_duplicate"):
        a, b = ours[reason], theirs[reason]
        sets_a = {frozenset({k} | v) for k, v in a.items()}
        sets_b = {frozenset({k} | v) for k, v in b.items()}
        same_kept = sum(1 for k, v in a.items() if b.get(k) == v)
        print(f"{reason}: Ferrotensor {len(a)} clusters, {sum(map(len, a.values()))} dropped; "
              f"DataTrove {len(b)} clusters, {sum(map(len, b.values()))} dropped; "
              f"{len(sets_a & sets_b)} clusters the same, {same_kept} of them with the same row kept")
        for cluster in sorted(sets_a ^ sets_b, key=sorted):
            differ += 1
            side = "only Ferrotensor" if cluster in sets_a else "only DataTrove"
            print(f"  {side}: " + "; ".join(f"{m} {texts.get(m, '')[:60]!r}" for m in sorted(cluster)))
        for k in sorted(k for k, v in a.items() if frozenset({k} | v) in sets_b and b.get(k) != v):
            differ += 1
            kept_b = next(x for x, v in b.items() if frozenset({x} | v) == frozenset({k} | a[k]))
            print(f"  kept: Ferrotensor {k}, DataTrove {kept_b}")
    sys.exit(1 if differ else 0)


class Peak:
    """Peak PSS and RSS of a process and its children measured together across /proc."""

    def __init__(self, pid):
        import threading

        self.pid, self.peak_pss, self.peak_rss, self.done = pid, 0, 0, False
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def tree_kib(self):
        children = collections.defaultdict(list)
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    stat = open(f"/proc/{entry}/stat").read()
                    children[int(stat.rsplit(")", 1)[1].split()[1])].append(int(entry))
                except OSError:
                    pass
        total_pss, total_rss, todo = 0, 0, [self.pid]
        while todo:
            pid = todo.pop()
            todo.extend(children.get(pid, []))
            pss = None
            try:
                for line in open(f"/proc/{pid}/smaps_rollup"):
                    if line.startswith("Pss:"):
                        pss = int(line.split()[1])
                        break
            except OSError:
                pass
            rss = 0
            try:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1])
                        break
            except OSError:
                pass
            total_rss += rss
            total_pss += pss if pss is not None else rss
        return total_pss, total_rss

    def watch(self):
        import time

        while not self.done:
            pss, rss = self.tree_kib()
            self.peak_pss = max(self.peak_pss, pss)
            self.peak_rss = max(self.peak_rss, rss)
            time.sleep(0.05)

    def stop(self):
        self.done = True
        self.thread.join()
        return self.peak_pss, self.peak_rss


def measured(command):
    """Wall seconds, peak PSS MiB, and peak RSS MiB of `command`."""
    import time

    start = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak = Peak(child.pid)
    if child.wait() != 0:
        raise SystemExit(f"failed: {command}")
    pss_kib, rss_kib = peak.stop()
    return time.perf_counter() - start, pss_kib / 1024, rss_kib / 1024


def datatrove_pipeline(work, inputs, tasks, cfg):
    """DataTrove's exact and MinHash deduplication of the `.jsonl` files in `inputs`, written out."""
    from datatrove.executor import LocalPipelineExecutor
    from datatrove.pipeline.dedup import (
        ExactDedupConfig, ExactDedupFilter, ExactDedupSignature, ExactFindDedups,
        MinhashConfig, MinhashDedupBuckets, MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature,
    )
    from datatrove.pipeline.filters import LambdaFilter
    from datatrove.pipeline.readers import JsonlReader
    from datatrove.pipeline.writers import JsonlWriter

    d = lambda *p: os.path.join(work, *p)
    run = lambda stage, steps, n: LocalPipelineExecutor(pipeline=steps, tasks=n, workers=min(n, tasks), logging_dir=d("logs", stage)).run()
    # The rows that `ferrotensor data` takes in: broken text out, in every stage that reads them.
    usable = lambda: LambdaFilter(lambda doc: not broken(doc.text))
    exact = ExactDedupConfig(content_getter=lambda doc: simplify_text(doc.text, cfg))
    minhash = MinhashConfig(norm_config=cfg)
    per_bucket = max(1, tasks // minhash.num_buckets)
    run("exact1", [JsonlReader(inputs), usable(), ExactDedupSignature(d("exact_sigs"), config=exact)], tasks)
    run("exact2", [ExactFindDedups(d("exact_sigs"), d("exact_dups"), config=exact)], 1)
    run("exact3", [JsonlReader(inputs), usable(), ExactDedupFilter(d("exact_dups"), config=exact), JsonlWriter(d("exact_out"), compression=None)], tasks)
    run("minhash1", [JsonlReader(d("exact_out")), MinhashDedupSignature(d("sigs"), config=minhash, language="eng")], tasks)
    run("minhash2", [MinhashDedupBuckets(d("sigs"), d("buckets"), config=minhash)], minhash.num_buckets * per_bucket)
    run("minhash3", [MinhashDedupCluster(d("buckets"), d("remove"), config=minhash)], 1)
    run("minhash4", [JsonlReader(d("exact_out")), MinhashDedupFilter(d("remove")), JsonlWriter(d("final"), compression=None)], tasks)


def timing(binary, work, runs, tasks, *paths):
    """Both tools in turns on the same files, DataTrove with TASKS tasks; one JSON line a run."""
    import platform
    from importlib.metadata import version

    threads = len(os.sched_getaffinity(0))
    model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    dt_ver = version("datatrove")
    spacy_ver = version("spacy")
    inputs = os.path.dirname(os.path.abspath(paths[0]))
    assert all(os.path.dirname(os.path.abspath(p)) == inputs for p in paths), "the files must share one folder"
    for i in range(int(runs)):
        for tool in ("datatrove", "ferrotensor"):
            out = os.path.join(work, f"{tool}-{i}")
            if tool == "datatrove":
                command = [sys.executable, "-I", os.path.abspath(__file__), "datatrove-pipeline", out, inputs, tasks]
            else:
                command = [binary, "data", *paths, "--out", out, "--threads", str(tasks), "--json"]
            seconds, pss_mib, rss_mib = measured(command)
            print(json.dumps({"tool": tool, "run": i, "seconds": round(seconds, 2), "peak_pss_mib": round(pss_mib), "peak_rss_mib": round(rss_mib), "tasks": int(tasks), "available_threads": threads, "cpu": model, "files": len(paths), "datatrove": dt_ver, "spacy": spacy_ver}), flush=True)


def words(path, out):
    tokenizer = load_word_tokenizer("eng")
    with open(out, "w", encoding="utf-8") as f:
        for kind, text in texts(path):
            simple = simplify_text(text, ROWS if kind == "rows" else DOCUMENTS)
            f.write(json.dumps({"kind": kind, "text": simple, "words": tokenizer.word_tokenize(simple)}, ensure_ascii=False) + "\n")


# Pieces that exercise spaCy's prefix, suffix, infix, URL and special-case rules.
PIECES = (
    list("abcXYZ019 .,;:!?'\"()[]{}<>-+*/^=~_#&%$€£°…—–‘’“”«»「」·") + ["\u3000", "\t", "\n", "\u00a0"]
    + ["e.g.", "U.S.", "Mr.", "don't", "can't", "y'all", ":)", ":-(", "<3", "o.O", "(:", "'s", "n't", "''", "``"]
    + ["5km", "10kg", "3m/s", "US$", "C$", "1.5", "2+2", "x-ray", "a--b", "a/b", "a:b", "A.B", "b.C", "°C.", "AB."]
    + ["http://", "https://www.", "example.com", "a@b.co", "10.0.0.1", "192.168.1.1", "8.8.8.8", ":8080", "/path?q=1#x"]
    + ["Ünï", "ß", "Σ", "ж", "Ж", "١٢", "٣.٤", "漢字", "ア", "😀", "©", "™", "½", "²", "ﬁ", "İ"]
)


def words_fuzz(n, seed, out):
    import random

    rng = random.Random(int(seed))
    tokenizer = load_word_tokenizer("eng")
    with open(out, "w", encoding="utf-8") as f:
        for _ in range(int(n)):
            text = "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 30)))
            f.write(json.dumps({"kind": "fuzz", "text": text, "words": tokenizer.word_tokenize(text)}, ensure_ascii=False) + "\n")


def main():
    command, *args = sys.argv[1:]
    if command == "run":
        run(*args)
    elif command == "time":
        timing(*args)
    elif command == "measure":
        seconds, pss_mib, rss_mib = measured(args)
        print(json.dumps({"command": args, "seconds": round(seconds, 2), "peak_pss_mib": round(pss_mib), "peak_rss_mib": round(rss_mib)}), flush=True)
    elif command == "datatrove-pipeline":
        work, inputs, tasks = args
        datatrove_pipeline(work, inputs, int(tasks), DOCUMENTS)
    elif command == "words":
        words(*args)
    elif command == "words-fuzz":
        words_fuzz(*args)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
