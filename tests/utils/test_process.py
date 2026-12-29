import multiprocessing
import signal
import socket
from concurrent.futures import ThreadPoolExecutor

import httpx
import psutil

from tests.utils.process import serve_until_terminated, wait_for_shutdown


def test_termination_signal_handler_exits_cleanly():
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(target=wait_for_shutdown, args=(ready, "handler"))
    try:
        process.start()
        assert ready.wait(15)

        process.terminate()
        process.join(timeout=10)

        assert process.exitcode == 128 + signal.SIGTERM
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)


def test_loop_termination_drains_server_before_exiting():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    ready, request_started, lifespan_stopped = (context.Event() for _ in range(3))
    process = context.Process(
        target=serve_until_terminated,
        args=(ready, request_started, lifespan_stopped, port),
    )
    children = []
    try:
        process.start()
        assert ready.wait(15)
        children = psutil.Process(process.pid).children(recursive=True)
        assert children

        with ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(
                httpx.get, f"http://127.0.0.1:{port}/slow", timeout=10
            )
            assert request_started.wait(10)
            process.terminate()

            assert response.result().status_code == 200

        process.join(timeout=15)
        assert process.exitcode == 128 + signal.SIGTERM
        assert lifespan_stopped.is_set()
        assert all(not child.is_running() for child in children)
    finally:
        for child in children:
            if child.is_running():
                child.kill()
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
