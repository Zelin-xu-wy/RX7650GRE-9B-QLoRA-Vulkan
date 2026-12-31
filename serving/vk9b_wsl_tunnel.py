#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WSL-side reverse tunnel exposing the Windows Vulkan 9B server on
127.0.0.1:8770 for router_wsl.py, matching NET_9B without changing the router.
Windows bridge connects outbound to 127.0.0.1:18776 and relays to the
Windows Vulkan llama-server at 127.0.0.1:8776.
"""
import queue
import select
import socket
import threading
import time

ROUTER_ADDR = ("127.0.0.1", 8770)
BRIDGE_ADDR = ("127.0.0.1", 18776)
_workers = queue.Queue(maxsize=64)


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
    try:
        sock.close()
    except Exception:
        pass


def _bridge_accept_loop(listener: socket.socket) -> None:
    while True:
        conn, addr = listener.accept()
        try:
            conn.settimeout(None)
            _workers.put(conn, timeout=5.0)
        except queue.Full:
            log("vk9b bridge worker queue full; dropping connection from %s" % (addr,))
            _close(conn)
        except Exception as exc:
            log("vk9b bridge accept enqueue error: %s" % exc)
            _close(conn)


def _bridge_listener() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(BRIDGE_ADDR)
    s.listen(64)
    return s


def _router_listener() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(ROUTER_ADDR)
    s.listen(64)
    return s


def _worker_alive(sock: socket.socket) -> bool:
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return True
        peek = sock.recv(1, socket.MSG_PEEK)
        return bool(peek)
    except Exception:
        return False


def _get_live_worker(deadline: float):
    while True:
        remain = deadline - time.time()
        if remain <= 0:
            return None
        try:
            worker = _workers.get(timeout=remain)
        except queue.Empty:
            return None
        if _worker_alive(worker):
            return worker
        _close(worker)


def _serve_client(client: socket.socket) -> None:
    worker = None
    try:
        client.settimeout(None)
        worker = _get_live_worker(time.time() + 2.5)
        if worker is None:
            body = b'{"status":"bridge_unavailable","error":"vk9b win bridge not connected"}'
            hdr = (
                "HTTP/1.1 503 Service Unavailable\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: %d\r\n"
                "Connection: close\r\n\r\n" % len(body)
            ).encode("ascii")
            try:
                client.sendall(hdr + body)
            except Exception:
                pass
            return
        worker.settimeout(None)
        t = threading.Thread(target=_pipe, args=(client, worker), daemon=True)
        t.start()
        _pipe(worker, client)
        t.join(timeout=60.0)
    except Exception as exc:
        log("client relay error: %s" % exc)
    finally:
        if worker is not None:
            _close(worker)
        _close(client)


def _router_accept_loop(listener: socket.socket) -> None:
    while True:
        client, _addr = listener.accept()
        threading.Thread(target=_serve_client, args=(client,), daemon=True).start()


def main() -> None:
    bridge_listener = _bridge_listener()
    router_listener = _router_listener()
    log("vk9b wsl tunnel ready: router=%s:%d bridge=%s:%d" % (
        ROUTER_ADDR[0], ROUTER_ADDR[1], BRIDGE_ADDR[0], BRIDGE_ADDR[1]))
    threading.Thread(target=_bridge_accept_loop, args=(bridge_listener,), daemon=True).start()
    _router_accept_loop(router_listener)


if __name__ == "__main__":
    main()
