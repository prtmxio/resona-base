import asyncio
from collections.abc import AsyncIterator

from resona_live.frames import Frame, Interrupt


class Processor:
    def __init__(self, maxsize: int = 4):
        self.inbox: asyncio.Queue[Frame] = asyncio.Queue(maxsize)
        self.next: Processor | None = None
        self.turn = 0

    async def process(self, frame: Frame) -> AsyncIterator[Frame]:
        yield frame

    def on_system(self, frame: Frame) -> None:
        if isinstance(frame, Interrupt):
            self.turn = max(self.turn, frame.turn)
            while not self.inbox.empty():
                self.inbox.get_nowait()

    async def push(self, frame: Frame) -> None:
        if self.next is not None and frame.turn >= self.turn:
            await self.next.inbox.put(frame)

    async def run(self) -> None:
        while True:
            frame = await self.inbox.get()
            if frame.turn < self.turn:
                continue
            async for out in self.process(frame):
                await self.push(out)


class Pipeline:
    def __init__(self, *procs: Processor):
        self.procs = procs
        for a, b in zip(procs, procs[1:]):
            a.next = b

    async def put(self, frame: Frame) -> None:
        await self.procs[0].inbox.put(frame)

    def broadcast(self, frame: Frame) -> None:
        for p in self.procs:
            p.on_system(frame)

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tg:
            for p in self.procs:
                tg.create_task(p.run())
