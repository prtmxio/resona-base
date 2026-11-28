import asyncio
import dataclasses
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from resona_live.frames import Frame, Interrupt, Transcript
from resona_live.pipeline import Pipeline, Processor


class Upper(Processor):
    async def process(self, frame):
        yield dataclasses.replace(frame, text=frame.text.upper())


class Sink(Processor):
    def __init__(self, delay: float = 0.0, **kw):
        super().__init__(**kw)
        self.got: list[Frame] = []
        self.delay = delay

    async def process(self, frame):
        if self.delay:
            await asyncio.sleep(self.delay)
        self.got.append(frame)
        # the unreachable yield makes this an async generator that emits nothing
        return
        yield


async def drain(sink: Sink, n: int):
    while len(sink.got) < n:
        await asyncio.sleep(0.001)


async def run_until(pipe: Pipeline, coro):
    task = asyncio.create_task(pipe.run())
    try:
        await asyncio.wait_for(coro, 10)
    finally:
        task.cancel()


def test_frames_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Transcript(0, "hi").text = "x"


def test_static_frame():
    sink = Sink()
    pipe = Pipeline(Upper(), sink)

    async def main():
        await pipe.put(Transcript(0, "hi"))
        await drain(sink, 1)

    asyncio.run(run_until(pipe, main()))
    assert sink.got[0].text == "HI"


def test_fifo():
    sink = Sink()
    pipe = Pipeline(Upper(), sink)

    async def main():
        for i in range(100):
            await pipe.put(Transcript(0, str(i)))
        await drain(sink, 100)

    asyncio.run(run_until(pipe, main()))
    assert [f.text for f in sink.got] == [str(i) for i in range(100)]


def test_backpressure():
    sink = Sink(delay=0.01, maxsize=2)
    up = Upper(maxsize=2)
    pipe = Pipeline(up, sink)
    elapsed = 0.0

    async def main():
        nonlocal elapsed
        t0 = time.perf_counter()
        for i in range(10):
            await pipe.put(Transcript(0, str(i)))
        elapsed = time.perf_counter() - t0
        await drain(sink, 10)

    asyncio.run(run_until(pipe, main()))
    assert len(sink.got) == 10
    # 2 queues of 2 plus 2 in-flight absorb 6 frames; the other 4 each wait on the 10 ms sink
    assert elapsed >= 0.03


def test_offload_through_processor():
    pool = ThreadPoolExecutor(max_workers=1)
    gaps = []

    class Blocking(Processor):
        async def process(self, frame):
            await asyncio.get_running_loop().run_in_executor(pool, time.sleep, 0.5)
            yield frame

    async def heartbeat():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    sink = Sink()
    pipe = Pipeline(Blocking(), sink)
    elapsed = 0.0

    async def main():
        nonlocal elapsed
        hb = asyncio.create_task(heartbeat())
        t0 = time.perf_counter()
        await pipe.put(Transcript(0, "a"))
        await pipe.put(Transcript(0, "b"))
        await drain(sink, 2)
        elapsed = time.perf_counter() - t0
        hb.cancel()

    asyncio.run(run_until(pipe, main()))
    pool.shutdown()
    assert elapsed >= 1.0
    assert max(gaps) <= 0.1


def test_interrupt_hook():
    class Slow(Processor):
        async def process(self, frame):
            await asyncio.sleep(0.05)
            yield frame

    slow, sink = Slow(), Sink()
    pipe = Pipeline(slow, sink)

    async def main():
        for i in range(5):
            await pipe.put(Transcript(0, str(i)))
        await asyncio.sleep(0.01)
        pipe.broadcast(Interrupt(1))
        assert slow.inbox.qsize() == 0
        await pipe.put(Transcript(1, "new"))
        await drain(sink, 1)
        await asyncio.sleep(0.2)

    asyncio.run(run_until(pipe, main()))
    assert [f.text for f in sink.got] == ["new"]


def test_seam():
    code = (
        "import sys, resona_live.pipeline, resona_live.frames; "
        "sys.exit('resona_base' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
