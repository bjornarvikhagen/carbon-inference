"""Measure Carbon's restart prefix reuse and a stream interrupted by a long prefill."""
import argparse
import http.client
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from stream import local_server


def complete(port, prompt, tokens):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/v1/completions", json.dumps(dict(
        prompt=prompt, max_tokens=tokens, temperature=0, ignore_eos=True)),
        {"Content-Type": "application/json"})
    result = json.load(conn.getresponse())
    conn.close()
    if result["usage"]["completion_tokens"] != tokens:
        raise RuntimeError("Incomplete response")
    return result


def pressure(args):
    """Evict 11 of 50 prefix pages on Qwen2.5-1.5B with FP16 KV."""
    original = list(range(300, 1101))
    competing = list(range(2000, 2385))
    with local_server(args.server, args.model, kv_mb=28) as port:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics")
        blocks = json.load(conn.getresponse())["kv_total_blocks"]
        conn.close()
        if blocks != 64:
            raise RuntimeError(f"Pressure test requires a 64-page pool, found {blocks}")
        hits = []
        for prompt in (original, original, competing, original):
            usage = complete(port, prompt, 1)["usage"]
            hits.append(usage["prompt_tokens_details"]["cached_tokens"])
        print(f"cached_tokens={hits}")
        if hits != [0, 800, 0, 624]:
            raise RuntimeError("Unexpected retained prefix under eviction pressure")


def prefix(args, directory):
    path = directory / "prefix.txt"
    prefix = Path("tests/sample.txt").read_text() * 6
    path.write_text(prefix)
    prompt = prefix + "\nThe main idea of this passage is"
    reference = None
    for case in ("cold", "create", "restore"):
        options = [] if case == "cold" else [
            "--prefix-file", str(path), "--prefix-snapshot", str(directory / "prefix.carbon-kv")]
        start = time.perf_counter()
        with local_server(args.server, args.model, *options) as port:
            ready = time.perf_counter()
            answer = complete(port, prompt, 16)
            usage = answer["usage"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            ttft = answer["x_carbon_metrics"]["ttft_ms"]
            text = answer["choices"][0]["text"]
            if case == "create":
                reference = text
            if case == "restore" and (text != reference or not cached):
                raise RuntimeError("Restored response differs from warmed response")
            print(f"{case} ready_ms={1000*(ready-start):.1f} ttft_ms={ttft:.1f} "
                  f"cached={cached}/{usage['prompt_tokens']}", flush=True)


def compete(port, pool):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/v1/completions", json.dumps(dict(
        prompt="Count from one to one hundred. 1, 2,", temperature=0,
        max_tokens=64, ignore_eos=True, stream=True)), {"Content-Type": "application/json"})
    times = []
    for line in conn.getresponse():
        if line.strip() == b"data: [DONE]":
            break
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        if event["choices"][0]["finish_reason"] is None:
            times.append(time.perf_counter())
            if len(times) == 5:
                other = pool.submit(complete, port, list(range(500, 1524)), 1)
    conn.close()
    if len(times) != 64:
        raise RuntimeError("Incomplete stream")
    return max(t-s for s, t in zip(times, times[1:])) * 1000, other.result()["x_carbon_metrics"]["ttft_ms"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--server", default="build/carbon-serve")
    parser.add_argument("--pressure", action="store_true", help="Only run the Qwen2.5-1.5B eviction test")
    args = parser.parse_args()
    if args.pressure:
        pressure(args)
        raise SystemExit
    with tempfile.TemporaryDirectory() as name:
        prefix(args, Path(name))
    for limit in (63, 127, 255, 0, 64):
        with local_server(args.server, args.model, "--no-prefix-cache", "--mixed-prefill", str(limit)) as port:
            with ThreadPoolExecutor(1) as pool:
                compete(port, pool)
                gaps, delays = zip(*(compete(port, pool) for _ in range(3)))
                print(f"mixed_prefill={limit} max_gap_ms={median(gaps):.1f} "
                      f"other_ttft_ms={median(delays):.1f}", flush=True)
