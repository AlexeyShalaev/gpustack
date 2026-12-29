"""Spawn targets that do not import the test modules in child processes."""

import multiprocessing
import signal
import threading
from multiprocessing.synchronize import Event


def wait_for_shutdown(ready: Event, mode: str = "terminate") -> None:
    """Signal readiness and wait for the process lifecycle test to stop this child."""
    if mode == "tree":
        child = multiprocessing.get_context("spawn").Process(
            target=wait_for_shutdown, args=(ready,)
        )
        child.start()
        child.join()
        return
    if mode == "kill":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    elif mode == "handler":
        from gpustack.utils.process import add_signal_handlers

        add_signal_handlers()
    ready.set()
    if mode != "exit":
        threading.Event().wait()


def serve_until_terminated(
    ready: Event, request_started: Event, lifespan_stopped: Event, port: int
) -> None:
    """Serve a slow endpoint next to a child process and an endless task."""
    import asyncio
    from contextlib import asynccontextmanager

    import uvicorn
    from fastapi import FastAPI

    from gpustack.utils.process import add_signal_handlers_in_loop, serve_gracefully

    @asynccontextmanager
    async def lifespan(app):
        yield
        lifespan_stopped.set()

    app = FastAPI(lifespan=lifespan)

    @app.get("/slow")
    async def slow():
        request_started.set()
        await asyncio.sleep(1)
        return "done"

    async def main():
        add_signal_handlers_in_loop()
        context = multiprocessing.get_context("spawn")
        context.Process(target=wait_for_shutdown, args=(context.Event(),)).start()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, timeout_graceful_shutdown=5
        )
        server = uvicorn.Server(config)
        serving = asyncio.create_task(serve_gracefully(server))
        while not server.started:
            await asyncio.sleep(0.05)
        ready.set()
        await asyncio.gather(serving, asyncio.Event().wait())

    asyncio.run(main())
