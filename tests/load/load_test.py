"""Many people at once, against a running server.

Each simulated analyst starts missions, follows them live and reads the list of runs. The test
fails if a request fails, a run does not finish, or reading becomes slow while missions compute.

    python tests/load/load_test.py http://127.0.0.1:8000 --users 12 --seconds 30

Start the server with a high ADIE_RATE_LIMIT, because all users share one key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

KEY = {"X-API-Key": "demo-analyst"}


async def analyst(
    client: httpx.AsyncClient, number: int, end: float, log: dict[str, list[float]]
) -> None:
    async def timed(name: str, method: str, url: str, **kwargs: object) -> httpx.Response:
        start = time.perf_counter()
        response = await client.request(method, url, headers=KEY, **kwargs)  # type: ignore[arg-type]
        response.raise_for_status()
        log[name].append(time.perf_counter() - start)
        return response

    turn = 0
    while time.monotonic() < end:
        config = {
            "seed": number * 1000 + turn,
            "strategy": ("greedy_mc", "hybrid")[turn % 2],
            "environment": ("cybersecurity", "supply_chain", "infrastructure")[number % 3],
            "auto_approve": True,
        }
        start = time.perf_counter()
        run_id = (await timed("start a run", "POST", "/api/runs", json=config)).json()["id"]
        closed = None
        url = f"/api/runs/{run_id}/events"
        async with client.stream("GET", url, headers=KEY) as stream:
            async for line in stream.aiter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    if event["type"] == "closed":
                        closed = event["status"]
        if closed != "finished":
            raise RuntimeError(f"run {run_id} ended as {closed}")
        log["full mission"].append(time.perf_counter() - start)
        for _ in range(3):
            await timed("list runs", "GET", "/api/runs")
            await timed("health", "GET", "/api/health")
        turn += 1


async def reader(client: httpx.AsyncClient, end: float, log: dict[str, list[float]]) -> None:
    """Somebody who only looks, at a steady pace, so that slow replies cannot hide."""
    while time.monotonic() < end:
        start = time.perf_counter()
        (await client.get("/api/runs", headers=KEY)).raise_for_status()
        log["list runs, steady"].append(time.perf_counter() - start)
        await asyncio.sleep(0.1)


async def main(url: str, users: int, seconds: float, slowest: float) -> None:
    names = ("start a run", "full mission", "list runs", "list runs, steady", "health")
    log: dict[str, list[float]] = {n: [] for n in names}
    end = time.monotonic() + seconds
    limits = httpx.Limits(max_connections=users * 3 + 5)
    async with (
        httpx.AsyncClient(base_url=url, timeout=60, limits=limits) as client,
        asyncio.TaskGroup() as tasks,
    ):
        tasks.create_task(reader(client, end, log))
        for number in range(users):
            tasks.create_task(analyst(client, number, end, log))
    print(f"{users} analysts, {seconds:.0f} s, {len(log['full mission'])} missions")
    for name, values in log.items():
        ranked = sorted(values)
        p50, p95 = (ranked[min(len(ranked) - 1, int(q * len(ranked)))] for q in (0.5, 0.95))
        print(f"{name:20} n={len(ranked):5}  p50 {p50 * 1000:7.0f} ms  p95 {p95 * 1000:7.0f} ms")
        if name == "list runs, steady" and p95 > slowest:
            raise SystemExit(f"reading is too slow under load: {p95:.2f} s, limit {slowest} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--slowest", type=float, default=1.0, help="limit on p95 of reads, in s")
    a = parser.parse_args()
    asyncio.run(main(a.url, a.users, a.seconds, a.slowest))
