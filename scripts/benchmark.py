#!/usr/bin/env python3
"""
Reproduce the GLM-5.2 / 8xA100 benchmark from
https://gist.github.com/timinar/c8d2eca4e2ea7d11db57a1e6e62d06a2

Reported numbers to beat:
    concurrency  1  ->  56 tok/s decode,   282 tok/s total
    concurrency 32  -> 625 tok/s decode, 3,127 tok/s total

Methodology (matching the gist): 512-token prompt, 128-token generation, greedy.
"decode tok/s" = generated tokens / decode time, where decode time excludes TTFT.
"total tok/s"  = (prompt + generated) tokens / wall time.
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request

# A prompt that tokenizes to ~512 tokens. Repeated filler keeps the token count
# stable across runs so decode timing is the only variable.
FILLER = (
    "The mixture-of-experts architecture routes each token through a small "
    "subset of expert feed-forward networks, which decouples total parameter "
    "count from per-token compute cost. "
)


def build_prompt(tokenizer, target_tokens):
    """Grow the filler until it hits target_tokens, then trim to exact length."""
    text = FILLER
    while len(tokenizer.encode(text)) < target_tokens:
        text += FILLER
    ids = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(ids)


def post(url, payload, timeout=1800):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def discover_served_model(base_url):
    """Return the only model advertised by an OpenAI-compatible server."""
    with urllib.request.urlopen(base_url + "/v1/models", timeout=30) as r:
        payload = json.loads(r.read())
    model_ids = [item["id"] for item in payload.get("data", []) if item.get("id")]
    if len(model_ids) != 1:
        raise RuntimeError(
            "--served-model is required when /v1/models does not return "
            f"exactly one model (got {model_ids})"
        )
    return model_ids[0]


def percentile(values, quantile):
    """Linearly interpolated percentile without an external dependency."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def stream_request(base_url, model, prompt, max_tokens):
    """One streaming completion. Returns (ttft, total_time, n_generated)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,   # force exactly max_tokens so runs are comparable
        "temperature": 0.0,         # greedy
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    ttft = None
    n_chunks = 0
    usage = None

    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                n_chunks += 1

    total = time.perf_counter() - start
    n_gen = (usage or {}).get("completion_tokens") or n_chunks
    return ttft if ttft is not None else total, total, n_gen


def run_concurrency(base_url, model, prompt, max_tokens, concurrency, n_prompt_tokens):
    results = []
    lock = threading.Lock()

    def worker():
        try:
            r = stream_request(base_url, model, prompt, max_tokens)
            with lock:
                results.append(r)
        except Exception as e:                      # noqa: BLE001
            with lock:
                results.append(("ERR", str(e), 0))

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    wall_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall_start

    ok = [r for r in results if r[0] != "ERR"]
    errs = [r for r in results if r[0] == "ERR"]
    if not ok:
        return {"concurrency": concurrency, "error": errs[0][1] if errs else "all failed"}

    ttfts = [r[0] for r in ok]
    totals = [r[1] for r in ok]
    gens = [r[2] for r in ok]
    total_gen = sum(gens)

    # Decode throughput: generated tokens / time spent decoding (excludes prefill).
    decode_tps = sum(
        g / (tot - ttft) for ttft, tot, g in ok if tot > ttft
    )
    # Aggregate view: everything the server processed over the wall clock.
    total_tps = (total_gen + n_prompt_tokens * len(ok)) / wall

    return {
        "concurrency": concurrency,
        "requests_ok": len(ok),
        "requests_err": len(errs),
        "wall_s": round(wall, 2),
        "ttft_mean_s": round(statistics.mean(ttfts), 3),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(percentile(ttfts, 0.95), 3),
        "request_latency_mean_s": round(statistics.mean(totals), 3),
        "request_latency_p50_s": round(statistics.median(totals), 3),
        "request_latency_p95_s": round(percentile(totals, 0.95), 3),
        "prompt_tokens_total": n_prompt_tokens * len(ok),
        "gen_tokens_total": total_gen,
        "decode_tok_s": round(decode_tps, 1),
        "output_tok_s_wall": round(total_gen / wall, 1),
        "total_tok_s": round(total_tps, 1),
        "per_stream_decode_tok_s": round(decode_tps / len(ok), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:39928")
    ap.add_argument("--model", required=True, help="local tokenizer/checkpoint path")
    ap.add_argument(
        "--served-model",
        default=None,
        help="OpenAI API model ID; auto-discovered when the server exposes one model",
    )
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--warmup", action="store_true", default=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt = build_prompt(tok, args.prompt_tokens)
    n_prompt = len(tok.encode(prompt))
    served_model = args.served_model or discover_served_model(args.base_url)
    print(
        f"served model: {served_model}; prompt tokens: {n_prompt}; "
        f"max tokens: {args.max_tokens}",
        flush=True,
    )

    if args.warmup:
        print("warmup (also absorbs the one-time Triton JIT compile)...", flush=True)
        t0 = time.perf_counter()
        stream_request(args.base_url, served_model, prompt, 8)
        print(f"warmup done in {time.perf_counter()-t0:.1f}s", flush=True)

    all_results = []
    for c in args.concurrency:
        print(f"\n--- concurrency {c} ---", flush=True)
        r = run_concurrency(
            args.base_url, served_model, prompt, args.max_tokens, c, n_prompt
        )
        all_results.append(r)
        print(json.dumps(r, indent=2), flush=True)

    print("\n=== SUMMARY (vs gist: c=1 -> 56/282, c=32 -> 625/3127) ===", flush=True)
    print(f"{'conc':>5} {'decode tok/s':>13} {'total tok/s':>12} {'ttft p50':>9}", flush=True)
    for r in all_results:
        if "error" in r:
            print(f"{r['concurrency']:>5}  ERROR: {r['error'][:60]}", flush=True)
        else:
            print(
                f"{r['concurrency']:>5} {r['decode_tok_s']:>13} "
                f"{r['total_tok_s']:>12} {r['ttft_p50_s']:>9}",
                flush=True,
            )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
