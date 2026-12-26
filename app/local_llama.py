"""Private loopback llama.cpp process for Live, CUA 9B backend, and offline benchmarks."""
import http.client
import json
import os
from contextlib import contextmanager
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time

try:
    from app.windows_guard import InferenceJob
except Exception:
    InferenceJob = None


_TRANSIENT_WINERRORS = frozenset({10053, 10054, 10057, 10058})


def _is_transient_conn_error(exc: BaseException) -> bool:
    if isinstance(exc, (http.client.HTTPException, http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in _TRANSIENT_WINERRORS:
        return True
    return False


def _attach_job(process):
    if InferenceJob is None or not hasattr(process, "_handle"):
        return None
    try:
        return InferenceJob(process)
    except Exception:
        return None


def _build_args(root, port, key, model, context=4096, cache="f16", *,
                mmproj=None, lora=None, no_mmproj_offload=False,
                cache_ram=0, reasoning="off",
                batch_size=256, ubatch_size=256,
                image_min_tokens=None, image_max_tokens=None,
                mtmd_batch_max_tokens=None, jinja=True):
    args = [
        str(root / "llama-server.exe"),
        "--offline",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        key,
        "-m",
        str(model),
        "-np",
        "1",
        "--load-mode",
        "none",
        "-lv",
        "3",
        "-ngl",
        "all",
        "--fit",
        "off",
        "-c",
        str(context),
        "-b",
        str(int(batch_size)),
        "-ub",
        str(int(ubatch_size)),
        "-fa",
        "on",
        "-ctk",
        cache,
        "-ctv",
        cache,
        "--cache-ram",
        str(int(cache_ram)),
        "--reasoning",
        str(reasoning),
    ]
    if jinja:
        args.append("--jinja")
    if mmproj is not None:
        args.extend(["--mmproj", str(mmproj)])
        if no_mmproj_offload:
            args.append("--no-mmproj-offload")
        if image_min_tokens is not None:
            args.extend(["--image-min-tokens", str(int(image_min_tokens))])
        if image_max_tokens is not None:
            args.extend(["--image-max-tokens", str(int(image_max_tokens))])
        if mtmd_batch_max_tokens is not None:
            args.extend(["--mtmd-batch-max-tokens", str(int(mtmd_batch_max_tokens))])
    if lora is not None:
        args.extend(["--lora", str(lora)])
    return args


class LocalLlamaClient:
    """Persistent keep-alive HTTP client with SSE streaming, GBNF grammar & instant abort."""

    def __init__(self, host, port, key, process=None):
        self.host = host
        self.port = port
        self.key = key
        self.process = process
        self._lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._conn = None
        self._active_conn = None

    def _headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.key,
            "Connection": "keep-alive",
        }

    def _ensure_alive(self):
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError("Local worker exited")

    def _drain_response(self, resp):
        """Drain remaining HTTP/1.1 chunked terminator bytes so keep-alive stays idle."""
        try:
            resp.read()
        except Exception:
            self._drop_conn()
            return
        if hasattr(resp, "isclosed") and not resp.isclosed():
            self._drop_conn()

    def _get_conn(self, timeout):
        conn = self._conn
        if conn is not None:
            prev_resp = getattr(conn, "_HTTPConnection__response", None)
            if prev_resp is not None and hasattr(prev_resp, "isclosed") and not prev_resp.isclosed():
                self._drop_conn()
                conn = None
        if conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            self._conn = conn
        else:
            conn.timeout = timeout
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout)
                except OSError:
                    pass
        return conn

    def _drop_conn(self):
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def abort(self):
        """Immediately close any in-flight socket to unblock streaming/completion."""
        with self._active_lock:
            conn = self._active_conn
        if conn is not None:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            try:
                conn.close()
            except Exception:
                pass

    def __call__(self, data=None, *, timeout=180):
        self._ensure_alive()
        with self._lock:
            payload = json.dumps(data).encode("utf-8") if data is not None else None
            path = "/v1/chat/completions" if data is not None else "/health"
            method = "POST" if data is not None else "GET"
            req_timeout = timeout if data is not None else 2
            for attempt in range(2):
                conn = self._get_conn(req_timeout)
                with self._active_lock:
                    self._active_conn = conn
                try:
                    conn.request(method, path, payload, self._headers())
                    resp = conn.getresponse()
                    raw = resp.read()
                    body = json.loads(raw)
                    if resp.status != 200 and data is not None:
                        raise ValueError(body)
                    return body
                except Exception as exc:
                    self._drop_conn()
                    if _is_transient_conn_error(exc) and attempt == 0:
                        self._ensure_alive()
                        continue
                    raise
                finally:
                    with self._active_lock:
                        if self._active_conn is conn:
                            self._active_conn = None

    def stream(self, data, on_delta=None, *, stop=None, timeout=60,
               grammar=None, cache_prompt=True):
        """Stream `/v1/chat/completions` SSE deltas with optional GBNF grammar & prefix caching."""
        self._ensure_alive()
        body = dict(data)
        body["stream"] = True
        if cache_prompt is not None:
            body["cache_prompt"] = bool(cache_prompt)
        if grammar:
            body["grammar"] = grammar
        payload = json.dumps(body).encode("utf-8")
        parts = []
        finish_reason = None
        usage = None
        first_token_at = None
        started = time.perf_counter()

        with self._lock:
            for attempt in range(2):
                if stop is not None and stop.is_set():
                    raise RuntimeError("Cancelled")
                conn = self._get_conn(timeout)
                with self._active_lock:
                    self._active_conn = conn
                try:
                    conn.request("POST", "/v1/chat/completions", payload, self._headers())
                    resp = conn.getresponse()
                    if resp.status != 200:
                        err = resp.read(8192).decode("utf-8", "replace")
                        self._drop_conn()
                        raise ValueError(f"llama-server HTTP {resp.status}: {err}")
                    while True:
                        if stop is not None and stop.is_set():
                            self._drop_conn()
                            raise RuntimeError("Cancelled")
                        line = resp.readline(65537)
                        if not line:
                            break
                        s = line.strip()
                        if not s or s.startswith(b":"):
                            continue
                        if not s.startswith(b"data:"):
                            continue
                        raw = s[5:].strip()
                        if raw == b"[DONE]":
                            self._drain_response(resp)
                            break
                        event = json.loads(raw)
                        if event.get("usage"):
                            usage = event["usage"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = (choice.get("delta") or {}).get("content") or ""
                        if delta:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            parts.append(delta)
                            if on_delta is not None:
                                on_delta(delta)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                    if hasattr(resp, "isclosed") and not resp.isclosed():
                        self._drain_response(resp)
                    return {
                        "content": "".join(parts),
                        "finish_reason": finish_reason or "stop",
                        "usage": usage,
                        "ttft_ms": round((first_token_at - started) * 1000, 2) if first_token_at else None,
                        "total_ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                except Exception as exc:
                    self._drop_conn()
                    if _is_transient_conn_error(exc) and attempt == 0 and not parts and not (stop is not None and stop.is_set()):
                        self._ensure_alive()
                        continue
                    raise
                finally:
                    with self._active_lock:
                        if self._active_conn is conn:
                            self._active_conn = None

    def close(self):
        self.abort()
        with self._lock:
            self._drop_conn()


@contextmanager
def worker(model, context=4096, cache="f16", *, shutdown=None,
           mmproj=None, lora=None, no_mmproj_offload=False,
           cache_ram=0, reasoning="off",
           batch_size=256, ubatch_size=256,
           image_min_tokens=None, image_max_tokens=None,
           mtmd_batch_max_tokens=None, jinja=True):
    root = Path.home() / "AppData/Local/Programs/Ollama/lib/ollama"
    cuda = root / "cuda_v12"
    env = dict(
        os.environ,
        GGML_BACKEND_PATH=str(cuda / "ggml-cuda.dll"),
        PATH=os.pathsep.join([str(cuda), str(root), os.environ["PATH"]]),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    args = _build_args(
        root, port, key, model, context=context, cache=cache,
        mmproj=mmproj, lora=lora, no_mmproj_offload=no_mmproj_offload,
        cache_ram=cache_ram, reasoning=reasoning,
        batch_size=batch_size, ubatch_size=ubatch_size,
        image_min_tokens=image_min_tokens, image_max_tokens=image_max_tokens,
        mtmd_batch_max_tokens=mtmd_batch_max_tokens, jinja=jinja,
    )
    start = time.perf_counter()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(
            args, stdout=subprocess.DEVNULL if shutdown is not None else log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW
        )
        job = _attach_job(p)
        client = LocalLlamaClient("127.0.0.1", port, key, process=p)

        try:
            while time.perf_counter() - start < 240 and p.poll() is None:
                if shutdown is not None and shutdown.is_set():
                    raise RuntimeError("Stopped")
                try:
                    if client().get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Worker did not start")
            if shutdown is None:
                print("ready s", time.perf_counter() - start, flush=True)
            yield client
        finally:
            client.close()
            if job is not None:
                job.close()
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
            if shutdown is not None:
                lines = []
            else:
                log.seek(0)
                lines = log.read().decode(errors="replace").splitlines()
            for line in lines:
                if any(
                    x in line
                    for x in ("buffer size", "offloaded", "error", "failed", "CUDA0:", "flash_attn")
                ):
                    print(line.replace(key, "..."))
            if 0 < len(lines) < 20:
                print(str(lines).replace(key, "..."))
