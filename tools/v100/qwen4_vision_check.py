#!/usr/bin/env python3
"""Image and video checks against a running ninfer-serve started with --vision (BENCHMARKS.md, section 12).

    qwen4_vision_check.py OUT.jsonl [--url http://127.0.0.1:8080] [--api-key KEY] [--fixtures DIR] [--corpus PATH]

1. correctness: six files (five images and a 24-frame video in tools/v100/vision-fixtures/) with a question
   whose answer is known, three times each (the second and third time the server may reuse its checkpoint);
2. three images in one prompt;
3. follow-up: an image, then a text question about it in the same conversation;
4. an image after a 30K-token document;
5. interference: a 900-token text answer alone, then while four image questions arrive, then while four
   text questions arrive. Its decode speed in each case is recorded.

Every record carries `ok` (the answer contains what the question asks for). Only the standard library is used.
"""
import argparse
import base64
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_bench as qb

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--api-key", default="")
ap.add_argument("--host-header", default="")
ap.add_argument("--fixtures", default=str(Path(__file__).resolve().parent / "vision-fixtures"))
ap.add_argument("--corpus", default=str(qb.DEFAULT_CORPUS))
args = ap.parse_args()
url, out_path, imgdir = args.url, args.out, args.fixtures
c = qb.Client(url, "qwen4-35b-a3b", args.api_key, args.host_header, args.corpus)
out = open(out_path, "a")

def uri(name):
    kind = {"png": "image/png", "jpg": "image/jpeg", "mp4": "video/mp4"}[name.rsplit(".", 1)[1]]
    return f"data:{kind};base64," + base64.b64encode(open(f"{imgdir}/{name}", "rb").read()).decode()


def img(name):
    if name.endswith(".mp4"):
        return {"type": "video_url", "video_url": {"url": uri(name)}}
    return {"type": "image_url", "image_url": {"url": uri(name)}}


def ask(parts, max_tokens=48, history=None):
    messages = list(history or []) + [{"role": "user", "content": parts}]
    t = time.time()
    data, wall = c.post({"model": c.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                         "chat_template_kwargs": {"enable_thinking": False}}, 900)
    tm = data.get("timings", {})
    text = data["choices"][0]["message"].get("content") or ""
    return {"text": text, "wall": round(wall, 3), "ttft": round((tm.get("prompt_ms") or 0) / 1000, 3),
            "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
            "decode_tps": round(tm.get("predicted_per_second") or 0, 1)}, messages


def log(rec):
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print(json.dumps(rec), flush=True)


CASES = [
    ("card.png", "What color is the shape and what does the text say? Answer briefly.", [["red"], ["test card 7"]]),
    ("chart.png", "Which day has the most visitors, and how many? Answer briefly.", [["tue"], ["45"]]),
    ("invoice.png", "What is the invoice number and the total? Answer briefly.", [["58213"], ["347.20", "347,20"]]),
    ("small.png", "What shape is shown and what color is it? Answer briefly.", [["triangle"], ["green"]]),
    ("big.jpg", "What words are written in the image? Answer briefly.", [["purple"], ["elephant"]]),
    ("ball.mp4", "In which direction does the ball move? Answer briefly.", [["right"]]),
]


def correct(text, wants):
    low = text.lower()
    return all(any(w in low for w in group) for group in wants)


# 1 + 2: correctness and per-size timing
for rep in range(3):
    for name, q, wants in CASES:
        r, _ = ask([img(name), {"type": "text", "text": q}])
        log({"test": "image", "rep": rep, "file": name, "ok": correct(r["text"], wants), **r})

r, _ = ask([img("card.png"), img("chart.png"), img("invoice.png"),
            {"type": "text", "text": "Three images. Give: 1) the card's text, 2) the busiest day, 3) the invoice total."}], 96)
log({"test": "three-images", "ok": correct(r["text"], [["test card 7"], ["tue"], ["347.20", "347,20"]]), **r})

# 3: follow-up on the same conversation
r1, msgs = ask([img("chart.png"), {"type": "text", "text": "Describe this chart in one sentence."}], 64)
hist = msgs + [{"role": "assistant", "content": r1["text"]}]
r2, _ = ask([{"type": "text", "text": "Which day had the fewest visitors, and how many?"}], 48, hist)
log({"test": "follow-up", "first": r1, "ok": correct(r2["text"], [["thu"], ["8"]]), **r2})

# 4: image with a 30K document before it
doc = c.document(30000)
r, _ = ask([{"type": "text", "text": doc}, img("invoice.png"),
            {"type": "text", "text": "Ignore the document. What is the invoice total in the image?"}], 48)
log({"test": "image-after-30k", "ok": correct(r["text"], [["347.20", "347,20"]]), **r})

# 5: interference with a decoding text request
long_q = [{"type": "text", "text": "Write a detailed 900-word story about a lighthouse keeper who finds a map."}]


def text_decode():
    r, _ = ask(long_q, 900)
    return r


for rep in range(2):
    alone = text_decode()
    with cf.ThreadPoolExecutor(2) as ex:
        f = ex.submit(text_decode)
        time.sleep(1.5)
        imgs = []
        for name, q, wants in CASES[:4]:
            r, _ = ask([img(name), {"type": "text", "text": q}])
            imgs.append({"file": name, "ok": correct(r["text"], wants), "wall": r["wall"], "ttft": r["ttft"]})
        beside = f.result()
    # the same with four short text questions instead of the images, for comparison
    with cf.ThreadPoolExecutor(2) as ex:
        f = ex.submit(text_decode)
        time.sleep(1.5)
        for k in range(4):
            ask([{"type": "text", "text": f"In one sentence, what is {k + 3} times {k + 11}? ({rep})"}])
        beside_text = f.result()
    log({"test": "interference", "rep": rep, "alone_tps": alone["decode_tps"], "beside_images_tps": beside["decode_tps"],
         "beside_text_tps": beside_text["decode_tps"], "same_text": alone["text"] == beside["text"], "images": imgs})
