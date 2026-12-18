"""Time real single-client chat through a temporary loopback Carbon server."""
import argparse
from contextlib import contextmanager
import http.client
import json
import socket
import subprocess
import time
from statistics import mean


def measure(port, prompt, tokens):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    payload = dict(messages=[dict(role="user", content=prompt)], temperature=0,
                   max_tokens=tokens, stream=True)
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(response.read())
    times, chunks = [], []
    usage = {}
    for line in response:
        if line.strip() == b"data: [DONE]":
            break
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        delta = event["choices"][0]["delta"]
        if "content" in delta:
            times.append(time.perf_counter())
            chunks.append(delta["content"])
        if "usage" in event:
            usage = event["usage"]
    else:
        raise RuntimeError("SSE stream ended early")
    conn.close()
    if len(times) < 2 or usage.get("completion_tokens") != len(times):
        raise RuntimeError(f"Incomplete chat response: {usage}")
    return "".join(chunks), len(times), 1000*(times[0]-start), (len(times)-1)/(times[-1]-times[0])


@contextmanager
def local_server(binary, model, *options, kv_mb=256):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [binary, "--model", model, "--backend", "metal", "--host", "127.0.0.1",
               "--port", str(port), "--kv-mb", str(kv_mb), *options]
    server = subprocess.Popen(command)
    try:
        for _ in range(600):
            if server.poll() is not None:
                raise RuntimeError("Carbon exited during startup")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            raise TimeoutError("Carbon startup timed out")
        yield port
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def run(args):
    options = ["--no-prefix-cache"]
    if args.draft_tokens:
        options.extend(["--draft-tokens", str(args.draft_tokens)])
    with local_server(args.server, args.model, *options) as port:
        reference, count, _, _ = measure(port, args.prompt, 128)
        print(reference, flush=True)
        rates, ttfts = [], []
        for _ in range(3):
            answer, n, ttft, rate = measure(port, args.prompt, 128)
            if answer != reference or n != count:
                raise RuntimeError("Greedy output changed across trials")
            rates.append(rate)
            ttfts.append(ttft)
            print(f"tokens={n} first_ms={ttft:.1f} decode_tps={rate:.2f}", flush=True)
        print(f"mean first_ms={mean(ttfts):.1f} decode_tps={mean(rates):.2f}")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics")
        metrics = json.load(conn.getresponse())
        conn.close()
        print(f"drafts accepted={metrics.get('draft_accepted', 0)} proposed={metrics.get('draft_proposed', 0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--draft-tokens", type=int, choices=range(8), default=0)
    parser.add_argument("--server", default="build/carbon-serve")
    parser.add_argument("--prompt", default="Write a Python function that merges overlapping intervals. "
                        "Include type hints, explain the algorithm and provide three example tests.")
    run(parser.parse_args())
