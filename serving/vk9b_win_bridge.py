# -*- coding: utf-8 -*-
"""Windows-side reverse bridge for the Vulkan 9B llama-server.

Maintains outbound connections to the WSL tunnel at 127.0.0.1:18776 and
relays them to the local Windows Vulkan llama-server at 127.0.0.1:8776.
"""
import socket
import threading
import time

WSL_HOST = "127.0.0.1"
WSL_PORT = 18776
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8776
POOL_SIZE = 6


def log(msg: str) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except Exception:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except Exception:
            pass


def _close(sock) -> None:
    if sock is not None:
        try:
            sock.close()
        except Exception:
            pass


def worker(idx: int) -> None:
    while True:
        s_wsl = None
        s_llama = None
        try:
            s_wsl = socket.create_connection((WSL_HOST, WSL_PORT), timeout=3.0)
            s_wsl.settimeout(None)
            first = s_wsl.recv(65536)
            if not first:
                _close(s_wsl)
                time.sleep(0.08)
                continue
            s_llama = socket.create_connection((LLAMA_HOST, LLAMA_PORT), timeout=5.0)
            s_llama.settimeout(None)
            s_llama.sendall(first)
            t = threading.Thread(target=_pipe, args=(s_wsl, s_llama), daemon=True)
            t.start()
            _pipe(s_llama, s_wsl)
            t.join(timeout=60.0)
        except Exception:
            time.sleep(0.5)
        finally:
            _close(s_wsl)
            _close(s_llama)
            time.sleep(0.08)


def main() -> None:
    log("vk9b win bridge starting: wsl=%s:%d llama=%s:%d pool=%d" % (
        WSL_HOST, WSL_PORT, LLAMA_HOST, LLAMA_PORT, POOL_SIZE))
    threads = []
    for i in range(POOL_SIZE):
        t = threading.Thread(target=worker, args=(i,), daemon=True)
        t.start()
        threads.append(t)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
