"""Time real single-client chat through a temporary loopback Carbon server."""
import argparse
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


def run(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [args.server, "--model", args.model, "--backend", "metal", "--host", "127.0.0.1",
               "--port", str(port), "--kv-mb", "256", "--no-prefix-cache"]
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
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--server", default="build/carbon-serve")
    parser.add_argument("--prompt", default="Write a Python function that merges overlapping intervals. "
                        "Include type hints, explain the algorithm and provide three example tests.")
    run(parser.parse_args())
