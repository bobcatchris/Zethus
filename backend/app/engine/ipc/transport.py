"""Channel transports: Windows named pipes and unix-domain sockets.

The client side is what the gateway needs (plan section 3.1: the gateway owns
process supervision and speaks to the core as a client). The server side lives
here only for the conformance mock core — a real ``zethus-core`` hosts its own
endpoints. Everything is blocking, byte-mode, no torch, stdlib only.

Windows note: one duplex channel is one pipe handle shared by a reader thread
and a writer thread. Synchronous handles serialize I/O internally, so a
blocking read in flight would starve every write until it completes — both
sides therefore run overlapped I/O (FILE_FLAG_OVERLAPPED, one event per
operation), which is also what the native core does. Writes are bounded
(``connect``'s ``write_timeout_ms``): a peer that never drains the pipe fails
the channel with TimeoutError instead of blocking the writer forever
(plan section 4.1 / Z-068).
"""
from __future__ import annotations

import os
import sys
import threading


class _Stream:
    """One connected channel. read_some/close are blocking; writes loop until
    the whole buffer is out (pipes and sockets may accept partial writes)."""

    def __init__(self, handle, read, write, close):
        self._handle = handle
        self._read = read
        self._write = write
        self._close = close
        self._close_lock = threading.Lock()
        self._closed = False

    @property
    def handle(self):
        return self._handle

    def read_some(self, count: int) -> bytes:
        return self._read(count)

    def write_all(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = self._write(view)
            if written is None:
                # socket.sendall (the unix-domain endpoints): returns None, and has already written the whole buffer or raised. Reading None
                # as "zero bytes written" re-sent the same frame until the peer gave up, so on POSIX no handshake ever completed.
                return
            view = view[written:]

    def close(self) -> None:
        # Once. A Windows handle value is handed out again as soon as it is closed, so a second close of it can land on a handle
        # another thread was just given (an event, the next pipe instance) and close that one instead.
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._close()
        except Exception:
            pass


# --- client ------------------------------------------------------------------------------
def connect(endpoint: str, timeout_s: float = 10.0, write_timeout_ms: int = 5000) -> _Stream:
    """Connect one channel to ``endpoint`` (a named pipe path on Windows,
    a unix-domain socket path elsewhere). Raises FileNotFoundError when
    nothing is listening — the caller turns that into NativeCoreUnavailable.
    ``write_timeout_ms`` bounds each write on Windows pipes (Z-068: a stalled
    peer raises TimeoutError instead of blocking the writer forever)."""
    if sys.platform == "win32":
        return _connect_winpipe(endpoint, timeout_s, write_timeout_ms)
    return _connect_uds(endpoint, timeout_s)


def _uds_closer(sock):
    """The close of a unix-domain stream: shutdown first, then close.

    ``close()`` alone does not end a connection another thread is blocked reading. The client's two pump threads sit in
    ``recv`` for the life of the session; on Linux an in-flight ``recv`` keeps the file description alive after ``close(fd)``,
    so the peer never saw an EOF and the core counted the session as open until this whole process died. A health probe that
    connects and closes (it does, per TTL) therefore left a session behind every time, and the ninth probe found the core
    "full" (control connection refused: 8 sessions are already open): the gateway then reported no core and routed to the
    Python worker. A Windows handle closed under a pending overlapped read is cancelled by the system; a socket is not.
    ``shutdown`` wakes the blocked reader (``recv`` returns b"") and sends the FIN the core is waiting for."""
    import socket

    def close() -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass                              # already closed by the peer: nothing to wake
        sock.close()
    return close


def _connect_uds(endpoint: str, timeout_s: float) -> _Stream:
    import socket
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    sock.connect(endpoint)                    # FileNotFoundError when nothing listens
    sock.settimeout(None)                     # blocking afterwards; pumps own their threads
    return _Stream(sock, sock.recv, sock.sendall, _uds_closer(sock))


# --- Windows overlapped plumbing (stdlib ctypes, no pywin32) ------------------------------
_FILE_FLAG_OVERLAPPED = 0x40000000
_GENERIC_READ_WRITE = 0xC0000000
_OPEN_EXISTING = 3
_ERROR_IO_PENDING = 997
_ERROR_MORE_DATA = 234
_ERROR_PIPE_CONNECTED = 535
_ERROR_PIPE_BUSY = 231
_ERROR_ACCESS_DENIED = 5   # Z-297: _serve_winpipe's retry guard names it; it was never defined
_ERROR_FILE_NOT_FOUND = 2
_ERROR_PATH_NOT_FOUND = 3     # Windows 11 24H2+: a missing pipe name can surface as 3, not 2
_ERROR_BROKEN_PIPE = 109
_ERROR_OPERATION_ABORTED = 995
_INVALID_HANDLE = 0xFFFFFFFFFFFFFFFF          # INVALID_HANDLE_VALUE, unsigned
_INFINITE = 0xFFFFFFFF
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102


def _win():
    """kernel32 pointers plus the OVERLAPPED structure; resolved once per process."""
    global _win_cache
    if _win_cache is not None:
        return _win_cache
    import ctypes as ct
    k32 = ct.windll.kernel32
    k32.CreateFileW.restype = ct.c_void_p
    k32.CreateNamedPipeW.restype = ct.c_void_p
    k32.CreateEventW.restype = ct.c_void_p
    k32.ReadFile.restype = ct.c_int
    k32.WriteFile.restype = ct.c_int
    k32.GetOverlappedResult.restype = ct.c_int
    k32.CancelIoEx.restype = ct.c_int

    class _Struct(ct.Structure):
        _fields_ = [("Internal", ct.c_void_p), ("InternalHigh", ct.c_void_p),
                    ("Offset", ct.c_uint32), ("OffsetHigh", ct.c_uint32),
                    ("hEvent", ct.c_void_p)]

    _win_cache = (k32, ct, _Struct)
    return _win_cache


_win_cache = None


def _win_io(handle: int, timeout_ms: int = 5000):
    """(read_fn, write_fn) doing overlapped kernel32 I/O on one pipe handle.

    ``timeout_ms`` bounds each *write*: a peer that stops draining the pipe fails the
    channel with TimeoutError instead of blocking the writer forever (plan section 4.1 /
    Z-068). Reads stay unbounded here — they run beside the writer, not on the caller's
    path, and carry their own deadline at the session layer."""
    k32, ct, ovl_struct = _win()

    def _event():
        ev = k32.CreateEventW(None, True, False, None)
        if not ev:
            raise OSError("CreateEventW failed")
        return ev

    def read(count: int) -> bytes:
        buf = ct.create_string_buffer(max(int(count), 1))
        got = ct.c_uint32(0)
        ovl = ovl_struct()
        ovl.hEvent = ev = _event()
        try:
            if not k32.ReadFile(ct.c_void_p(handle), buf, len(buf), None, ct.byref(ovl)):
                err = k32.GetLastError()
                if err not in (_ERROR_IO_PENDING, _ERROR_MORE_DATA):
                    raise OSError(f"pipe read failed (winerror {err})")
            if not k32.GetOverlappedResult(ct.c_void_p(handle), ct.byref(ovl),
                                           ct.byref(got), True):
                err = k32.GetLastError()
                if err in (_ERROR_BROKEN_PIPE, _ERROR_OPERATION_ABORTED):
                    return b""                     # peer closed / handle closed under us
                if err != _ERROR_MORE_DATA:
                    raise OSError(f"pipe read result failed (winerror {err})")
                # ERROR_MORE_DATA: `got` bytes were transferred, the rest stays queued —
                # exactly the chunked read_some contract; read_exact loops for the rest
            return buf.raw[:got.value]
        finally:
            k32.CloseHandle(ct.c_void_p(ev))

    def write(view: memoryview) -> int:
        data = bytes(view)
        sent = ct.c_uint32(0)
        ovl = ovl_struct()
        ovl.hEvent = ev = _event()
        try:
            if not k32.WriteFile(ct.c_void_p(handle), data, len(data), None, ct.byref(ovl)):
                err = k32.GetLastError()
                if err != _ERROR_IO_PENDING:
                    raise OSError(f"pipe write failed (winerror {err})")
            state = k32.WaitForSingleObject(ct.c_void_p(ev), timeout_ms)
            if state == _WAIT_TIMEOUT:
                if k32.CancelIoEx(ct.c_void_p(handle), ct.byref(ovl)):
                    # reap the aborted completion before ovl/ev go out of scope
                    k32.GetOverlappedResult(ct.c_void_p(handle), ct.byref(ovl),
                                            ct.byref(sent), True)
                    raise TimeoutError(f"pipe write timed out after {timeout_ms}ms")
                # nothing was pending any more: the write completed in the race window,
                # fall through and take its real result
            elif state != _WAIT_OBJECT_0:
                raise OSError(f"pipe write wait failed (wait state {state})")
            if not k32.GetOverlappedResult(ct.c_void_p(handle), ct.byref(ovl),
                                           ct.byref(sent), False):
                raise OSError(f"pipe write result failed (winerror {k32.GetLastError()})")
            return sent.value
        finally:
            k32.CloseHandle(ct.c_void_p(ev))

    return read, write


def _connect_winpipe(endpoint: str, timeout_s: float, write_timeout_ms: int = 5000) -> _Stream:
    """Byte-mode overlapped named pipe client (CreateFile semantics): retries a
    missing pipe name (ERROR_FILE_NOT_FOUND 2 or ERROR_PATH_NOT_FOUND 3) and
    ERROR_PIPE_BUSY until ``timeout_s`` elapses, then raises FileNotFoundError
    for the caller's NativeCoreUnavailable."""
    import time
    k32, ct, _ = _win()
    deadline = time.monotonic() + max(timeout_s, 0.0)
    delay = 0.05
    while True:
        handle = k32.CreateFileW(ct.c_wchar_p(endpoint), _GENERIC_READ_WRITE, 0, None,
                                 _OPEN_EXISTING, _FILE_FLAG_OVERLAPPED, None)
        if handle and handle != _INVALID_HANDLE:
            break
        err = k32.GetLastError()
        if err in (_ERROR_FILE_NOT_FOUND, _ERROR_PATH_NOT_FOUND, _ERROR_PIPE_BUSY) \
                and time.monotonic() < deadline:
            time.sleep(delay)
            delay = min(delay * 1.5, 0.5)
            continue
        if err in (_ERROR_FILE_NOT_FOUND, _ERROR_PATH_NOT_FOUND):
            # a missing name is "nothing is listening", whether the OS says 2 or 3
            raise FileNotFoundError(f"no named pipe server on {endpoint}")
        raise OSError(f"connect to {endpoint} failed (winerror {err})")
    read, write = _win_io(handle, timeout_ms=write_timeout_ms)
    return _Stream(handle, read, write, lambda: k32.CloseHandle(ct.c_void_p(handle)))


# --- server (conformance mock core only) --------------------------------------------------
def serve(endpoint: str, should_continue, timeout_s: float = 0.5):
    """Yield one connected _Stream per client at ``endpoint`` while
    ``should_continue()`` holds. Windows serves one single-instance byte-mode
    pipe after another; POSIX binds one unix-domain socket and loops accepts
    with ``timeout_s`` so the stop predicate is checked between clients."""
    if sys.platform == "win32":
        return _serve_winpipe(endpoint, should_continue)
    return _serve_uds(endpoint, should_continue, timeout_s)


def _serve_uds(endpoint: str, should_continue, timeout_s: float):
    import socket
    import os.path
    if os.path.exists(endpoint):
        os.unlink(endpoint)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(endpoint)
        server.listen(1)
        server.settimeout(timeout_s)
        while should_continue():
            try:
                sock, _addr = server.accept()
            except socket.timeout:
                continue                                  # stop check, then serve again
            except OSError:
                return                                    # listener closed under us
            sock.settimeout(None)
            yield _Stream(sock, sock.recv, sock.sendall, _uds_closer(sock))
    finally:
        try:
            server.close()
        finally:
            try:
                os.unlink(endpoint)
            except OSError:
                pass


def _serve_winpipe(endpoint: str, should_continue):
    """One single-instance overlapped byte-mode pipe per yield: the connect
    wait polls ``should_continue`` between event slices so a stopped mock is
    never wedged; after the client's session ends the loop serves the next
    instance."""
    import time
    k32, ct, ovl_struct = _win()
    PIPE_ACCESS_DUPLEX_OVERLAPPED = 0x00000003 | _FILE_FLAG_OVERLAPPED
    PIPE_TYPE_BYTE_READMODE_WAIT = 0x00000004 | 0x00000002 | 0x00000000
    while should_continue():
        # A busy single-instance name is transient under parallel load (another instance
        # still holds it): retry with backoff for a bounded window before giving up, so a
        # concurrent sweep cannot fail a probe that would pass a moment later (Z-116).
        import time as _time
        busy_deadline = _time.monotonic() + 5.0
        busy_delay = 0.02
        while True:
            handle = k32.CreateNamedPipeW(
                ct.c_wchar_p(endpoint), PIPE_ACCESS_DUPLEX_OVERLAPPED,
                PIPE_TYPE_BYTE_READMODE_WAIT, 1, 64 * 1024, 64 * 1024, 0, None)
            if handle not in (None, 0) and handle != _INVALID_HANDLE:
                break
            err = k32.GetLastError()
            if err in (_ERROR_PIPE_BUSY, _ERROR_ACCESS_DENIED) and _time.monotonic() < busy_deadline:
                _time.sleep(busy_delay)
                busy_delay = min(busy_delay * 1.5, 0.25)
                continue
            if not should_continue():
                return
            raise OSError(f"CreateNamedPipeW failed on {endpoint} (winerror {err})")
        stream = None       # once the handle is a stream's, the stream's close is the only one that closes it (Z-188: it was closed twice)
        try:
            ovl = ovl_struct()
            ovl.hEvent = ev = k32.CreateEventW(None, True, False, None)
            if not ev:
                raise OSError("CreateEventW failed")
            try:
                connected = True
                if not k32.ConnectNamedPipe(ct.c_void_p(handle), ct.byref(ovl)):
                    err = k32.GetLastError()
                    if err == _ERROR_PIPE_CONNECTED:
                        pass                              # client beat us to it
                    elif err == _ERROR_IO_PENDING:
                        while True:
                            state = k32.WaitForSingleObject(ct.c_void_p(ev), 250)
                            if state == 0:                # WAIT_OBJECT_0: a client is in
                                break
                            if not should_continue():
                                connected = False
                                break
                    else:
                        connected = False
                if not connected or not should_continue():
                    return
                read, write = _win_io(handle)
                stream = _Stream(handle, read, write, lambda: k32.CloseHandle(ct.c_void_p(handle)))
                yield stream
            finally:
                k32.CloseHandle(ct.c_void_p(ev))
        finally:
            if stream is not None:
                stream.close()          # a no-op when the session's own close already ran: the stream closes once
            else:
                k32.CloseHandle(ct.c_void_p(handle))
