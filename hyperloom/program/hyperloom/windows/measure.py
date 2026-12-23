# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Synthetic, exact-size llama.cpp workloads. No user data or network proxies."""

import hashlib
import http.client
import json
import math
import socket
import statistics
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from inference_suite import LoadRequestOutput, summarize_load


MS_PER_SECOND = 1000


@dataclass
class Completion:
    first: float
    end: float
    final: dict
    output: str
    ids: list[int]


def left(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Wall-clock budget exhausted")
    return seconds


@contextmanager
def _bounded_connection(port, deadline):
    # A socket timeout restarts for each read. Shutdown also interrupts headers,
    # partial SSE lines and slow /tokenize responses on the absolute deadline.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=left(deadline))
    try:
        conn.connect()
        with conn.sock.dup() as channel:

            def interrupt():
                with suppress(OSError):
                    channel.shutdown(socket.SHUT_RDWR)

            timer = threading.Timer(left(deadline), interrupt)
            timer.start()
            try:
                yield conn
            finally:
                timer.cancel()
                timer.join()
                left(deadline)
    finally:
        conn.close()


def _stream(res, deadline):
    first, fragments, ids = None, [], []
    for line in res:
        left(deadline)
        if not line.startswith(b"data:"):
            continue
        body = line[5:].strip()
        if body == b"[DONE]":
            break
        item = json.loads(body)
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("content", ""), str)
            or (item.get("tokens") is not None and not isinstance(item["tokens"], list))
        ):
            raise RuntimeError("Malformed completion stream")
        if "error" in item:
            raise RuntimeError(str(item["error"])[:400])
        if item.get("tokens") or item.get("content"):
            if first is None:
                first = time.perf_counter()
            fragments.append(item.get("content", ""))
            ids.extend(item.get("tokens") or [])
        if item.get("stop") is True and first is not None:
            return Completion(first, time.perf_counter(), item, "".join(fragments), ids)
    raise RuntimeError("Incomplete stream, no token or missing stop event")


def post(url, path, data, deadline):
    parts = urlsplit(url)
    if parts.hostname != "127.0.0.1" or parts.scheme != "http":
        raise ValueError("Expected a private local test process")
    with _bounded_connection(parts.port, deadline) as conn:
        conn.request("POST", path, json.dumps(data).encode(), {"Content-Type": "application/json"})
        with conn.getresponse() as res:
            if res.status != 200:
                raise RuntimeError(f"llama-server {path}: HTTP {res.status} {res.read(512).decode(errors='replace')}")
            if path == "/tokenize":
                return json.load(res)["tokens"]
            return _stream(res, deadline)


def prompts(url, isl, conc, deadline):
    def encode(text):
        return post(url, "/tokenize", {"content": text, "add_special": False}, deadline)

    pool = encode(" A small inference benchmark uses independent requests with a fixed length. " * 24)
    if not pool:
        raise RuntimeError("Empty tokenizer result")
    result = []
    for index in range(conc):
        suffix = encode(f"\nCounting from {index}: {index}, {index + 1}, {index + 2},")
        length = max(0, isl - len(suffix))
        body = (pool[index:] + pool * (length // len(pool) + 1))[:length]
        result.append(body + suffix[-isl:])
    return result


def request(url, prompt, osl, deadline):
    start = time.perf_counter()
    data = {
        "prompt": prompt,
        "n_predict": osl,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
        "return_tokens": True,
        "ignore_eos": True,
    }
    response = post(url, "/completion", data, deadline)
    first, end, final = response.first, response.end, response.final
    output, ids = response.output, response.ids
    t = final.get("timings")
    if not isinstance(t, dict):
        raise RuntimeError("Missing native timings")
    actual = t.get("prompt_n")
    count = t.get("predicted_n")
    if (
        type(actual) is not int
        or type(count) is not int
        or actual != len(prompt)
        or count != osl
        or final.get("truncated")
    ):
        raise RuntimeError(f"Length mismatch or truncation: input {actual}/{len(prompt)}, output {count}/{osl}")
    if final.get("stop_type") not in (None, "limit"):
        raise RuntimeError("Unexpected stop type for a fixed-length test")
    if not output.strip():
        raise RuntimeError("Empty generated text")
    if len(ids) != count or any(type(i) is not int or i < 0 for i in ids):
        raise RuntimeError("Incomplete token stream")

    def rate(key):
        val = t.get(key)
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise RuntimeError(f"Missing or invalid native {key}")
        return val

    return {
        "prompt_n": actual,
        "predicted_n": count,
        "prompt_ms": rate("prompt_ms"),
        "prefill_tps": rate("prompt_per_second"),
        "decode_tps": rate("predicted_per_second"),
        "ttft_ms": (first - start) * MS_PER_SECOND,
        "tpot_ms": (end - first) * MS_PER_SECOND / (count - 1) if count > 1 else None,
        "e2e_ms": (end - start) * MS_PER_SECOND,
        "output": output,
        "token_ids": ids,
        "stop_type": final.get("stop_type"),
        "digest": hashlib.sha256(json.dumps([ids, output]).encode()).hexdigest(),
    }


def batch(url, inputs, osl, deadline):
    barrier = threading.Barrier(len(inputs) + 1)

    def worker(tokens):
        barrier.wait(timeout=left(deadline))
        try:
            return request(url, tokens, osl, deadline)
        except (TimeoutError, InterruptedError):
            raise
        except (OSError, http.client.HTTPException, ValueError, RuntimeError, TypeError, KeyError) as exc:
            return {"error": str(exc)[:500]}

    with ThreadPoolExecutor(max_workers=len(inputs)) as workers:
        jobs = [workers.submit(worker, tokens) for tokens in inputs]
        start = time.perf_counter()
        barrier.wait(timeout=left(deadline))
        rows = [job.result() for job in jobs]
        duration = time.perf_counter() - start
    ok = [r for r in rows if "error" not in r]
    metrics = (
        summarize_load(
            [
                LoadRequestOutput(
                    success=True,
                    latency=r["e2e_ms"] / MS_PER_SECOND,
                    ttft=r["ttft_ms"] / MS_PER_SECOND,
                    prompt_len=r["prompt_n"],
                    output_tokens=r["predicted_n"],
                )
                for r in ok
            ],
            duration,
            [50, 95],
        )
        if ok
        else {"completed": 0}
    )
    if ok:
        for k in ("prefill_tps", "decode_tps"):
            metrics["mean_" + k] = statistics.fmean(r[k] for r in ok)
    return {"requests": rows, "elapsed_s": duration, "attempted": len(rows), "metrics": metrics}
