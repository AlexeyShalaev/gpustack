import psutil
import uvicorn
import asyncio
import logging
import signal
import os
import threading
from multiprocessing.process import BaseProcess
from typing import Dict


from gpustack.utils import platform

logger = logging.getLogger(__name__)

threading_stop_event = threading.Event()

termination_signal_handled = False

# uvicorn servers run through serve_gracefully(), keyed by their task.
graceful_servers: Dict[asyncio.Task, uvicorn.Server] = {}


def add_signal_handlers():
    signal.signal(signal.SIGTERM, handle_termination_signal)


def add_signal_handlers_in_loop():
    if platform.system() == "windows":
        # Windows does not support asyncio signal handlers.
        add_signal_handlers()
        return

    loop = asyncio.get_event_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        logger.debug(f"Adding signal handler for {sig}")
        loop.add_signal_handler(
            sig, lambda sig=sig: asyncio.create_task(shutdown_event_loop(sig, loop))
        )


async def serve_gracefully(server: uvicorn.Server) -> None:
    """
    Run a uvicorn server that shutdown_event_loop stops before it cancels the
    remaining tasks, so in-flight requests and the app lifespan shutdown can
    finish. The server's timeout_graceful_shutdown bounds the wait.

    Args:
        server: The uvicorn server to run.
    """
    task = asyncio.current_task()
    graceful_servers[task] = server
    try:
        await server.serve()
    finally:
        graceful_servers.pop(task, None)


async def shutdown_event_loop(sig=None, loop=None):
    if threading_stop_event.is_set():
        # Already shutting down. uvicorn also re-raises the signal it caught
        # once its server has stopped, which lands here again.
        return
    logger.debug(f"Received signal: {sig}. Shutting down gracefully...")

    threading_stop_event.set()

    try:
        for server in graceful_servers.values():
            server.should_exit = True
        if graceful_servers:
            await asyncio.wait(list(graceful_servers))

        tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()

        # Wait for all tasks to complete
        await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        pass

    handle_termination_signal(sig=sig)


def handle_termination_signal(sig=None, frame=None):
    """
    Terminate all children of the current process, then exit with 128 plus
    the signal number, the status a process ended by that signal reports.
    """
    global termination_signal_handled
    if termination_signal_handled:
        return
    termination_signal_handled = True

    threading_stop_event.set()

    try:
        terminate_processes(psutil.Process().children(recursive=True))
    except Exception as e:
        logger.error(f"Error while terminating child processes: {e}")

    # Signalling this process would only reach this handler again, so exit
    # directly. This also keeps threads that are still blocked from holding
    # the process open.
    os._exit(128 + (sig or signal.SIGTERM))


def terminate_multiprocessing_process(process: BaseProcess) -> None:
    """Stop a child process tree while its Process object reaps the parent.

    Waiting for the parent through psutil would consume the exit status needed
    by multiprocessing to recognize that the child has stopped.
    """
    if not process.is_alive():
        return
    try:
        children = psutil.Process(process.pid).children(recursive=True)
        terminate_processes(children)
    except psutil.Error:
        pass
    process.terminate()
    process.join(timeout=3)
    if process.is_alive():
        process.kill()
        process.join(timeout=1)


def terminate_processes(processes):
    """
    Terminates a list of processes, attempting graceful termination first,
    then forcibly killing remaining ones if necessary.
    """
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue

    # Wait for processes to terminate and kill if still alive
    _, alive_processes = psutil.wait_procs(processes, timeout=3)
    while alive_processes:
        for process in alive_processes:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                continue
        _, alive_processes = psutil.wait_procs(alive_processes, timeout=1)


def terminate_process(process):
    """
    Terminates a single process, attempting graceful termination first,
    then forcibly killing it if necessary.
    """
    if process.is_running():
        try:
            process.terminate()
            process.wait(timeout=3)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=1)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                pass
