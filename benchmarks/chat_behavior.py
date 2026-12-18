"""Exercise real Carbon chat, long contexts, prefix changes, SSE and concurrent requests."""
import argparse
import http.client
import json
import re
import sys
import time
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

from stream import local_server


def loops(text):
    """Flag a repeated sentence or an adjacent loop spanning at least 24 words."""
    words = re.findall(r"\w+", text.casefold())
    for width in range(1, min(128, len(words)//3)+1):
        count = 0
        for i in range(width, len(words)):
            count = count + 1 if words[i] == words[i-width] else 0
            if count >= max(width*2, 24-width):
                return " ".join(words[i-width+1:i+1])
    seen = set()
    for sentence in re.split(r"[.!?\n]+", text.casefold()):
        sentence = " ".join(sentence.split())
        if len(sentence.split()) >= 8 and sentence in seen:
            return sentence
        seen.add(sentence)
    return ""


def user(text):
    return {"role": "user", "content": text}


def chat(port, messages, stream, limit, **sampling):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    payload = dict(messages=messages, temperature=0, max_tokens=limit, stream=stream)
    payload.update(sampling)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(response.read()[:256])
        if not stream:
            result = json.load(response)
            choice = result["choices"][0]
            return choice["message"]["content"], choice["finish_reason"], result["usage"]
        pieces, final = [], None
        for line in response:
            if line.strip() == b"data: [DONE]":
                if final is None:
                    raise ValueError("Missing finish reason")
                return "".join(pieces), final["choices"][0]["finish_reason"], final["usage"]
            if line.startswith(b"data: "):
                event = json.loads(line[6:])
                choice = event["choices"][0]
                if final is not None:
                    raise ValueError("Unexpected event after finish")
                pieces.append(choice["delta"].get("content", ""))
                if choice["finish_reason"]:
                    final = event
        raise ValueError("Truncated SSE stream")
    finally:
        conn.close()


def manifest(size, code="MARBLE"):
    rows = []
    for i in range(size):
        city = ["Turin", "Bergen", "York", "Kyoto", "Lima"][i % 5]
        item = ["tea", "coffee", "sugar", "rice", "oats", "pasta", "soap"][i % 7]
        rows.append(f"Delivery {i} to {city} contains {i%13+1} crates of {item}.")
    rows[size//2] = f"Priority delivery to Lisbon contains a blue guitar. Its tracking code is {code}."
    return "Here is the cargo manifest.\n" + "\n".join(rows) + "\n"


def check_context(check, long_rows):
    cities = [("Spain", "Madrid"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Norway", "Oslo"),
              ("France", "Paris"), ("Canada", "Ottawa"), ("Germany", "Berlin"), ("Peru", "Lima")]
    for i, (country, city) in enumerate([cities[0], cities[1], cities[0]]):
        check(f"switch-{i}", f"What is the capital of {country}? Only the city.", city, stream=i > 0)
    for stream in [False, True]:
        check(f"unicode-{stream}", "Reply with exactly these characters and nothing else: 🐧🌊🧊", "🐧🌊🧊", stream)
        check(f"penguin-{stream}", "Repeat exactly the following text: Hello 🐧!", r"Hello 🐧!", stream)
        check(f"stop-{stream}", "Copy this line verbatim: alpha BRAVO charlie delta", r"^alpha\s*$",
              stream, stop=["BRAVO"])
    question = "What is the tracking code of the priority delivery? Reply with only the code."
    for size in [32, 135, long_rows]:
        data = manifest(size)
        check(f"lookup-{size}", data + question, r"\bMARBLE\b")
        check(f"city-{size}", data + "Where is the priority shipment going? Answer with the city.", "Lisbon", True)
        check(f"item-{size}", data + "What is the priority item? Include its color.", r"blue.*guitar|guitar.*blue")
        check(f"replay-{size}", data + question, r"\bMARBLE\b", True)
    check("changed-middle", manifest(long_rows, "VIOLET") + question, r"\bVIOLET\b", True)
    check("original-again", data + question, r"\bMARBLE\b")
    history = [user(manifest(66) + question)]
    for name, query, expected in [("history", "", "MARBLE"), ("correction", "The code has changed to PLUM. Give only the new code.", "PLUM"),
                                  ("recall", "Which city will receive it?", "Lisbon"),
                                  ("recall-update", "What is its current code?", "PLUM")]:
        if query:
            history.append(user(query))
        answer = check(name, history, expected, True)
        history.append(dict(role="assistant", content=answer))
    shared = manifest(42) + "Ignore the deliveries. "
    def concurrent(pair):
        country, city = pair
        return check("parallel-" + country, shared + f"Give the capital of {country}.", city, True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(concurrent, cities))
    check("after-batch", "What is the capital of Canada?", "Ottawa")


def exercise(port, long_rows, prose_only=False):
    results = []
    lock = Lock()

    def check(name, prompt, expected="", stream=False, limit=48, **sampling):
        messages = [user(prompt)] if isinstance(prompt, str) else prompt
        row = dict(name=name, stream=stream)
        start = time.monotonic()
        try:
            text, reason, usage = chat(port, messages, stream, limit, **sampling)
            row.update(text=text, reason=reason, usage=usage, loop=loops(text))
            if not text.strip() or (expected and not re.search(expected, text, re.I)):
                row["miss"] = expected or "empty"
            if reason not in ("stop", "length") or not 0 < usage["completion_tokens"] <= limit:
                row["error"] = "Invalid finish or token count"
        except Exception as e:
            row["error"] = repr(e)
        row["seconds"] = round(time.monotonic() - start, 3)
        with lock:
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        return row.get("text", "")

    if not prose_only:
        check_context(check, long_rows)
    check("norwegian", "Skriv tre korte setninger på norsk om å stå på ski i fjellet.", stream=True, limit=192)
    check("code", "Write a Python function that merges overlapping intervals. Include type hints, "
          "explain the algorithm and provide three example tests.", r"def \w+", limit=1024)
    story = ("Write a story of about 350 words about a retired lighthouse keeper who learns to bake. "
             "Give it a satisfying ending and no title. Avoid repetition.")
    check("story", story, "lighthouse", True, 1024)
    check("story-sampled", story, "lighthouse", limit=1024, seed=42, temperature=0.65,
          top_k=40, top_p=0.9, repetition_penalty=1.05)
    check("long-summary", manifest(128) + "Write a brief summary in three sentences. Include the priority "
          "item, its destination and the tracking code. Do not list the individual deliveries.", "MARBLE", limit=384)
    check("explain", "Explain how a database index works, with two examples. Write about 400 words. "
          "End with a short explanation of when an index can hurt performance.", "index", limit=1024)
    check("after-long", "What is the capital of Spain? Only the city.", "Madrid", True)
    print(f"Requests: {len(results)}", file=sys.stderr)
    for key in ("error", "miss", "loop"):
        flagged = [row["name"] for row in results if row.get(key)]
        print(f"{key}: {len(flagged)} {', '.join(flagged)}", file=sys.stderr)
    if any(row.get("error") for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--server", default="build/carbon-serve")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--q8", action="store_true")
    parser.add_argument("--prose-only", action="store_true", help="Only test extended answers and topic change")
    parser.add_argument("--rows", type=int, default=425)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    options = ["--mixed-prefill", "127"]
    if args.draft:
        options.extend(["--draft-tokens", "7"])
    if args.q8:
        options.append("--kv-q8")
    with local_server(args.server, args.model, *options, kv_mb=1024) as port:
        exercise(port, args.rows, args.prose_only)
