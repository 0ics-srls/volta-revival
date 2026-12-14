#!/usr/bin/env python3
"""Benchmark a running ninfer-serve with Qwen4-35B-A3B: the measurements published in BENCHMARKS.md.

    qwen4_bench.py single OUT.jsonl --url http://127.0.0.1:8080 [options]
    qwen4_bench.py multi  OUT.jsonl --url http://127.0.0.1:8080 --sessions 1,2 --lengths 2048,30000,121000
    qwen4_bench.py decode-set OUT.jsonl --url http://127.0.0.1:8080
    qwen4_bench.py decode-ctx OUT.jsonl --url http://127.0.0.1:8080 --ctx 2k,30k,121k,512k
    qwen4_bench.py report OUT.jsonl [MORE.jsonl ...]

single  decode speed on four cases (math, edit, code, story), cold prompts by length, then a warm turn on top
        of a cached conversation. One request at a time.
multi   for each prompt length and each session count N: N different prompts sent at the same moment.
decode-set  greedy decode speed over 24 varied prompts (256 tokens each, thinking off), each prompt sent twice
        and the second answer measured. Fairer than single cases for comparing model files: a sampled case
        follows a different text on every file, and the drafter's acceptance depends on that text.
decode-ctx  every decode workload at each context length. For each length one document is read once (a cold
        prompt answered with "OK"); then each workload is asked as the next turn of that conversation, so the whole
        document is in context while the answer is written and only the new turn is processed. Workloads: the 24
        prompts of decode-set (one answer each) and the edit, code, math and story cases (--ctx-trials answers each).
report  prints the records of one or more result files as Markdown tables.

How a prompt is built: reference text cut to the requested length, a one-line "registry entry" hidden in its
middle and a question about that entry at the end. A reply is correct when it states the entry's tag. Every
prompt starts with a random nonce, so no prompt can be served from another one's cached prefix.

Timings are the server's own (the `timings` object of the response): `prompt_ms` is the time to the first token
without queueing, `prompt_per_second` the prompt tokens over that time, `predicted_per_second` the decode speed.
With several sessions the time to a session's first token is taken on the client's clock, since it includes the
wait for the other sessions.

Only the Python standard library is needed.
"""
import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = REPO / "eval/corpora/perplexity-1m/data/wikitext"
# Characters a token for English reference text with this tokenizer. The requested lengths are nominal: every
# record carries the prompt's real token count as the server counted it (prompt_n).
CHARS_PER_TOKEN = 4.055
TAG = "OMEGA-7493-V100"
NEEDLE = f"\n\nApollo-Nine Registry Entry: The assigned identification tag for project Apollo-Nine is {TAG}.\n\n"
QUESTION = ("\n\nQuestion: According to the Apollo-Nine Registry Entry in the text above, what is the assigned "
            "identification tag for project Apollo-Nine? State the exact tag first, then summarize three other "
            "topics mentioned in the compilation.")
LENGTHS = {"2k": 2048, "8k": 8192, "15k": 15000, "30k": 30000, "60k": 60000, "121k": 121000,
           "261k": 261000, "512k": 500000}
# Matmul work a prompt token costs in this model (cuBLAS products, expert MoE, router, attention), measured with
# a per-call trace of a 30.6K-token prompt: 5.98 GFLOP. Prompt tokens a second times this is the TFLOPS column.
GFLOP_PER_TOKEN = 5.98


class Client:
    def __init__(self, url, model, api_key, host_header, corpus):
        self.url, self.model = url.rstrip("/"), model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        if host_header:
            self.headers["Host"] = host_header
        self.corpus_path, self._text = Path(corpus), None

    @property
    def text(self):
        if self._text is None:  # read on first use: the decode set needs no reference text
            path = self.corpus_path
            files = sorted(path.glob("*.txt")) if path.is_dir() else [path] if path.is_file() else []
            if not files:
                sys.exit(f"no reference text at {path}: pass --corpus")
            self._text = "\n".join(f.read_text(encoding="utf-8") for f in files)
        return self._text

    def corpus(self, tokens, offset=0):
        chars = int(tokens * CHARS_PER_TOKEN)
        start = offset % len(self.text)
        return (self.text * (chars // len(self.text) + 2))[start:start + chars]

    def document(self, tokens):
        body = self.corpus(tokens - 120)
        mid = len(body) // 2
        return (f"Session {uuid.uuid4().hex}. Below is a compilation of reference articles. Answer the question "
                f"at the end.\n\n" + body[:mid] + NEEDLE + body[mid:])

    def post(self, payload, timeout):
        request = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                         headers=self.headers)
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        return data, time.monotonic() - started

    def chat(self, messages, max_tokens, timeout=5400):
        data, wall = self.post({"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, timeout)
        t = data.get("timings", {})
        text = data["choices"][0]["message"].get("content") or ""
        return {"wall_s": round(wall, 3), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                "ttft_s": round((t.get("prompt_ms") or 0) / 1000, 3),
                "prefill_tps": round(t.get("prompt_per_second") or 0, 1),
                "decode_tps": round(t.get("predicted_per_second") or 0, 1),
                "completion": data.get("usage", {}).get("completion_tokens"),
                "tag": TAG in text, "text": text}

    def generate(self, prompt, thinking, temperature, limit):
        return self.converse([{"role": "user", "content": prompt}], thinking, temperature, limit)

    def converse(self, messages, thinking, temperature, limit, timeout=3600):
        data, _ = self.post({"model": self.model, "messages": messages,
                             "max_completion_tokens": limit, "temperature": temperature, "top_p": 0.95, "seed": 7,
                             "chat_template_kwargs": {"enable_thinking": thinking}}, timeout)
        message = data["choices"][0]["message"]
        return data["timings"], data["usage"], (message.get("reasoning_content") or "") + (message.get("content") or "")


# name: (prompt, thinking, temperature, output limit). math and edit are greedy; code and story sample at 0.6.
DECODE_CASES = {
    "math": ("Give a detailed derivation of the exact probability distribution of the number of cycles "
             "in a uniformly random permutation. Derive and check the recurrence and the expectation "
             "and variance. Work through n=4 with exact fractions and verify by enumeration.", True, 0.0, 512),
    "code": ("Write a complete Python package for an append-only event store with snapshots, "
             "crash recovery, a command-line interface, and tests. Include all source files "
             "and a runnable example.", False, 0.6, 512),
    "story": ("Write the first 2,000 words of a mystery set in an isolated mountain observatory "
              "during a power outage. Use concrete clues, dialogue and an unreliable witness.", False, 0.6, 512),
}


def edit_fixture():
    """A 98-line file and the request to change one constant: the reply must be the file, exactly."""
    lines = ["DEFAULT_TIMEOUT = 30", ""]
    for index in range(24):
        lines.extend((f"def encode_{index}(value: int) -> str:",
                      f'    """Encode the value for record {index}."""',
                      f'    return f"record-{index}:{{value + {2 * index + 3}:08d}}"', ""))
    original = "\n".join(lines)
    prompt = ("Change only DEFAULT_TIMEOUT from 30 to 45. Return the entire modified file in one "
              "Python code block. Preserve all other lines.\n\n" f"```python\n{original}```")
    return prompt, original.replace("DEFAULT_TIMEOUT = 30", "DEFAULT_TIMEOUT = 45", 1)


DECODE_SET = [
    "Explain how a B-tree keeps itself balanced when keys are inserted, with a worked example of a node split.",
    "Write a Python function that parses ISO 8601 durations such as P3DT4H5M into seconds, with tests.",
    "Derive the closed form of the sum of the first n cubes and prove it by induction.",
    "Summarise the causes and consequences of the 1973 oil crisis in five paragraphs.",
    "Write a Rust implementation of a lock-free single-producer single-consumer ring buffer and explain the memory orderings.",
    "Describe step by step how TCP congestion control reacts to a single lost packet.",
    "Translate into French and then into German: 'The committee postponed its decision until the audit is complete, which annoyed the suppliers.'",
    "Give a recipe for a three-course vegetarian dinner for six, with a shopping list and timings.",
    "Write a SQL schema for a library lending system and five example queries with explanations.",
    "Explain the difference between variance and bias in machine learning with a concrete regression example and numbers.",
    "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
    "Compute the determinant and inverse of the matrix [[2,1,0],[1,3,1],[0,1,4]] showing every step.",
    "Write a Bash script that rotates log files older than seven days, compresses them and keeps a manifest.",
    "Explain how public-key certificates are validated in a TLS handshake, including chain building and revocation.",
    "List and explain ten common causes of memory leaks in long-running C++ services.",
    "Write a Go HTTP middleware that rate-limits clients by IP with a token bucket, with comments.",
    "Describe the life cycle of a star of one solar mass from cloud collapse to white dwarf.",
    "Write a formal business email declining a vendor's proposal while keeping the relationship open.",
    "Explain Dijkstra's algorithm and then trace it on a graph with six nodes that you define.",
    "Write a JavaScript function that debounces another function, and explain how it differs from throttling.",
    "Solve: a tank fills through two pipes in 6 and 9 hours and drains in 12 hours. How long to fill with all open? Show the working.",
    "Write unit tests in pytest for a function that validates IBAN numbers, including edge cases.",
    "Explain what a monad is to a programmer who knows Java, using Optional and CompletableFuture as examples.",
    "Describe how to diagnose a Linux server whose load average is high while CPU usage is low.",
]


def run_decode_set(client, out, a):
    for index, prompt in enumerate(DECODE_SET):
        messages = [{"role": "user", "content": prompt}]
        client.chat(messages, 256)  # the first answer warms the prompt up
        r = client.chat(messages, 256)
        record = {"phase": "decode-set", "prompt": index, "completion": r["completion"], "decode_tps": r["decode_tps"]}
        if a.keep_text:
            record["text"] = r["text"]
        log(out, record, keep_text=a.keep_text)


def run_decode_ctx(client, out, a):
    edit_prompt, expected = edit_fixture()
    cases = [("edit", edit_prompt, False, 0.0, 1600)] + [(n, *DECODE_CASES[n]) for n in ("code", "math", "story")]
    for name in [n for n in a.ctx.split(",") if n]:
        first = [{"role": "user", "content": client.document(LENGTHS[name])
                  + "\n\nRead the compilation above. Reply with the single word OK."}]
        r0 = client.chat(first, 8)
        log(out, {"phase": "ctx-read", "length": name, "prompt_n": r0["prompt_n"], "ttft_s": r0["ttft_s"],
                  "prefill_tps": r0["prefill_tps"], **gpu(a.gpu)})
        history = first + [{"role": "assistant", "content": r0["text"]}]
        jobs = [("varied", i, p, False, 0.0, 256) for i, p in enumerate(DECODE_SET[:a.ctx_set])]
        jobs += [(n, t, p, th, temp, lim) for n, p, th, temp, lim in cases for t in range(a.ctx_trials)]
        for case, index, prompt, thinking, temperature, limit in jobs:
            t, usage, text = client.converse(history + [{"role": "user", "content": prompt}], thinking, temperature, limit)
            record = {"phase": "ctx-decode", "length": name, "case": case, "index": index,
                      "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                      "completion": usage.get("completion_tokens"),
                      "decode_tps": round(t.get("predicted_per_second") or 0, 1)}
            if case == "edit":
                record["edit_exact"] = text.partition("```python\n")[2].partition("```")[0].rstrip() == expected.rstrip()
            log(out, record)


def gpu(index):
    if index is None:
        return {}
    try:
        out = subprocess.check_output(["nvidia-smi", "-i", index, "--query-gpu=memory.used,power.draw,temperature.gpu",
                                       "--format=csv,noheader,nounits"], timeout=10).decode().split(",")
        return {"vram_mib": int(out[0]), "power_w": float(out[1]), "temp_c": int(out[2])}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def log(out, record, keep_text=False):
    if not keep_text:
        record.pop("text", None)
    out.write(json.dumps(record) + "\n")
    out.flush()
    print(json.dumps(record), flush=True)


def run_single(client, out, a):
    cases = [(name, *spec) for name, spec in DECODE_CASES.items()]
    edit_prompt, expected = edit_fixture()
    cases.insert(1, ("edit", edit_prompt, False, 0.0, 1600))
    for name, prompt, thinking, temperature, limit in cases if a.decode_trials else []:
        for trial in range(a.decode_trials + 1):  # trial 0 warms the case up and is not reported
            t, usage, text = client.generate(prompt, thinking, temperature, limit)
            record = {"phase": "decode", "case": name, "trial": trial, "prompt_n": t.get("prompt_n"),
                      "completion": usage.get("completion_tokens"),
                      "decode_tps": round(t.get("predicted_per_second") or 0, 1)}
            if name == "edit":
                record["edit_exact"] = text.partition("```python\n")[2].partition("```")[0].rstrip() == expected.rstrip()
            log(out, record)
    for name in [n for n in a.cold.split(",") if n]:
        r = client.chat([{"role": "user", "content": client.document(LENGTHS[name]) + QUESTION}], a.max_tokens)
        log(out, {"phase": "cold", "length": name, **r, **gpu(a.gpu)})
    for name in [n for n in a.warm.split(",") if n]:
        first = [{"role": "user", "content": client.document(LENGTHS[name]) + QUESTION}]
        r1 = client.chat(first, a.max_tokens)
        reply = r1["text"]
        log(out, {"phase": "warm-first", "length": name, **r1})
        follow = first + [{"role": "assistant", "content": reply},
                          {"role": "user", "content": "Here is a new tool result:\n\n" + client.corpus(4096, 777777)
                           + "\n\nSummarize what the new tool result adds, in three sentences."}]
        turn = client.chat(follow, a.max_tokens)
        turn.pop("tag")  # the follow-up asks about the new text, not about the registry entry
        log(out, {"phase": "warm-turn", "length": name, **turn})


def run_multi(client, out, a):
    def one(tokens):
        return client.chat([{"role": "user", "content": client.document(tokens) + QUESTION}], a.max_tokens)
    for tokens in [int(s) for s in a.lengths.split(",")]:
        for n in [int(s) for s in a.sessions.split(",")]:
            started = time.monotonic()
            with cf.ThreadPoolExecutor(n) as pool:
                rs = list(pool.map(lambda _: one(tokens), range(n)))
            wall = time.monotonic() - started
            # A session's first token on the client's clock: its wall time less its decode time.
            first = [r["wall_s"] - ((r["completion"] or 0) / r["decode_tps"] if r["decode_tps"] else 0) for r in rs]
            log(out, {"phase": "multi", "sessions": n, "prompt_tokens": tokens, "wall_s": round(wall, 2),
                      "prompt_n": [r["prompt_n"] for r in rs],
                      "first_token_s": [round(x, 2) for x in first],
                      "session_pp_tps": [r["prefill_tps"] for r in rs],  # each session's own, by the server
                      "session_decode_tps": [r["decode_tps"] for r in rs],
                      "total_pp_tps": round(sum(r["prompt_n"] or 0 for r in rs) / max(first), 1),
                      "total_decode_tps": round(sum(r["decode_tps"] for r in rs), 1),
                      "tags": sum(r["tag"] for r in rs), **gpu(a.gpu)})


def report(paths):
    records = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines() if line.strip()]
    decode = {}
    for r in records:
        if r["phase"] == "decode" and r["trial"] > 0:
            decode.setdefault(r["case"], []).append(r)
    if decode:
        print("| decode case | tok/s (warm trials) | exact |\n|---|---|---|")
        for case, rs in decode.items():
            speeds = [r["decode_tps"] for r in rs]
            exact = "yes" if all(r.get("edit_exact") for r in rs) else "NO" if case == "edit" else ""
            print(f"| {case} | {min(speeds):.1f}-{max(speeds):.1f} | {exact} |")
        print()
    cold = [r for r in records if r["phase"] == "cold"]
    if cold:
        print("| prompt tokens | time to first token | prompt tok/s | TFLOPS | decode tok/s | reply |\n|---|---|---|---|---|---|")
        for r in cold:
            print(f"| {r['prompt_n']:,} | {r['ttft_s']:.2f} s | {r['prefill_tps']:,.0f} | "
                  f"{r['prefill_tps'] * GFLOP_PER_TOKEN / 1000:.1f} | {r['decode_tps']:.0f} | "
                  f"{'correct' if r['tag'] else 'WRONG'} |")
        print()
    for r in records:
        if r["phase"] == "warm-turn":
            print(f"warm turn on a {r['cache_n']:,}-token cached conversation: {r['prompt_n']:,} new tokens, "
                  f"{r['ttft_s']:.2f} s to the first token")
    dset = [r["decode_tps"] for r in records if r["phase"] == "decode-set"]
    if dset:
        import statistics
        print(f"\ndecode set, {len(dset)} prompts: mean {statistics.mean(dset):.1f} tok/s, median "
              f"{statistics.median(dset):.1f}, min {min(dset):.1f}, max {max(dset):.1f}")
    ctx = [r for r in records if r["phase"] == "ctx-decode"]
    if ctx:
        import statistics
        order = list(dict.fromkeys(r["length"] for r in ctx))
        names = [("varied", "24 varied prompts"), ("edit", "edited file"), ("code", "code"), ("math", "math"),
                 ("story", "story")]
        print("\n| context | " + " | ".join(label for _, label in names) + " |")
        print("|---" * (len(names) + 1) + "|")
        for length in order:
            read = next((r for r in records if r["phase"] == "ctx-read" and r["length"] == length), None)
            cells = []
            for case, _ in names:
                v = [r["decode_tps"] for r in ctx if r["length"] == length and r["case"] == case]
                if not v:
                    cells.append("")
                    continue
                cell = f"{statistics.mean(v):.0f}" if len(v) == 1 or max(v) - min(v) < 1 else \
                    f"{statistics.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})"
                if case == "edit":
                    exact = [r.get("edit_exact") for r in ctx if r["length"] == length and r["case"] == "edit"]
                    cell += "" if all(exact) else " NOT EXACT"
                cells.append(cell)
            label = f"{read['prompt_n']:,}" if read else length
            print(f"| {label} | " + " | ".join(cells) + " |")
        # prompt_n counts the tokens processed for the request, cache_n the tokens taken from the cache
        reads = {r["length"]: r["prompt_n"] for r in records if r["phase"] == "ctx-read"}
        reused = [r for r in ctx if (r.get("cache_n") or 0) >= 0.99 * reads.get(r["length"], 0)]
        new_tokens = max((r.get("prompt_n") or 0) for r in ctx)
        print(f"\ndecode tok/s, mean (range) over the answers. The document came from the cache for {len(reused)} "
              f"of {len(ctx)} answers; the most tokens any answer had to process first was {new_tokens:,}.")
    multi = [r for r in records if r["phase"] == "multi"]
    if multi:
        print("\n| prompt tokens each | sessions | first token, each | prompt tok/s, all | TFLOPS | decode tok/s, each "
              "| decode tok/s, all | replies |\n|---|---|---|---|---|---|---|---|")
        for r in multi:
            first = " / ".join(f"{x:.1f}" for x in r["first_token_s"])
            each = " / ".join(f"{x:.0f}" for x in r["session_decode_tps"])
            print(f"| {r['prompt_tokens']:,} | {r['sessions']} | {first} s | {r['total_pp_tps']:,.0f} | "
                  f"{r['total_pp_tps'] * GFLOP_PER_TOKEN / 1000:.1f} | {each} | {r['total_decode_tps']:.0f} | "
                  f"{r['tags']}/{r['sessions']} correct |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["single", "multi", "decode-set", "decode-ctx", "report"])
    p.add_argument("out", nargs="+", help="result file (JSON lines, appended); several files for report")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--api-key", default="", help="the server's --api-key, if it has one")
    p.add_argument("--host-header", default="", help="Host header to send (a name the server allows)")
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="a text file or a folder of *.txt files")
    p.add_argument("--gpu", default=None, help="nvidia-smi index or UUID to sample VRAM, power and temperature")
    p.add_argument("--cold", default="2k,8k,30k,60k,121k,261k,512k", help="single: cold prompt lengths")
    p.add_argument("--warm", default="30k", help="single: lengths that get a follow-up turn")
    p.add_argument("--decode-trials", type=int, default=3, help="single: warm trials a decode case (0: skip)")
    p.add_argument("--sessions", default="1,2", help="multi: session counts")
    p.add_argument("--lengths", default="2048,30000,121000", help="multi: prompt lengths in tokens")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--keep-text", action="store_true",
                   help="decode-set: keep each answer's text in its record (to compare greedy outputs between runs)")
    p.add_argument("--ctx", default="2k,8k,30k,60k,121k,261k,512k", help="decode-ctx: context lengths")
    p.add_argument("--ctx-trials", type=int, default=2, help="decode-ctx: answers per edit/code/math/story case")
    p.add_argument("--ctx-set", type=int, default=24, help="decode-ctx: how many of the 24 varied prompts")
    a = p.parse_args()
    if a.mode == "report":
        return report(a.out)
    client = Client(a.url, a.model, a.api_key, a.host_header, a.corpus)
    path = Path(a.out[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        client.chat([{"role": "user", "content": "Warm up. Reply OK."}], 8)
        {"single": run_single, "multi": run_multi, "decode-set": run_decode_set,
         "decode-ctx": run_decode_ctx}[a.mode](client, out, a)
    report([path])


if __name__ == "__main__":
    main()
