#!/usr/bin/env python3
"""Single-model continuous batching server. Run with --help for adapter selection."""
from __future__ import annotations

import argparse
import importlib
import json
import queue
import select
import socket
import threading
import time
import uuid
from collections import OrderedDict, Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


@dataclass
class Node:
    key: tuple = ()
    children: dict = field(default_factory=dict)
    # One descendant snapshot that can supply this compressed edge.
    source: tuple | None = None


class PrefixRadix:
    """Worker-owned LRU of immutable backend snapshots indexed by token IDs."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.root = Node()
        self.entries = OrderedDict()

    def _walk(self, key, insert=False):
        node = self.root
        depth = 0
        while depth < len(key):
            token = key[depth]
            child = node.children.get(token)
            if child is None:
                if insert:
                    node.children[token] = Node(key, source=key)
                break
            edge = child.key
            while depth < min(len(edge), len(key)) and edge[depth] == key[depth]:
                depth += 1
            if depth < len(edge):
                if insert:
                    split = Node(key[:depth], {edge[depth]: child}, key)
                    node.children[token] = split
                    if depth < len(key):
                        split.children[key[depth]] = Node(key, source=key)
                return child.source, depth
            node = child
        if insert and depth == len(key):
            node.source = key
        return node.source, depth

    def lookup(self, key):
        source, count = self._walk(key)
        if not count:
            return None, 0
        self.entries.move_to_end(source)
        return self.entries[source], count

    def put(self, key, snapshot):
        if not self.capacity or not key or snapshot is None:
            return
        self.entries[key] = snapshot
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.remove(next(iter(self.entries)))
        self._walk(key, True)

    def remove(self, key):
        del self.entries[key]
        path = []
        parent = self.root
        while len(parent.key) < len(key):
            token = key[len(parent.key)]
            path.append((parent, token))
            parent = parent.children[token]
        for parent, token in reversed(path):
            node = parent.children[token]
            if node.key in self.entries:
                node.source = node.key
            elif not node.children:
                del parent.children[token]
            elif len(node.children) == 1:
                parent.children[token] = next(iter(node.children.values()))
            else:
                node.source = next(iter(node.children.values())).source


@dataclass(eq=False)
class Request:
    id: str
    prompt: object
    chat: bool
    limit: int
    priority: int
    options: dict = field(default_factory=dict)
    created: int = field(default_factory=lambda: int(time.time()))
    submitted: float = field(default_factory=time.monotonic)
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    prompt_tokens: int = 0
    cached: int = 0
    generated: int = 0
    state: object = None
    ready: bool = False


class Backend:
    """Single worker calls all hooks. Adapter owns tokenization and KV lifetime."""

    def encode(self, request):
        """Return prompt token IDs, applying the model chat template if needed."""
        raise NotImplementedError

    def prefill(self, request, ids, snapshot, matched):
        """Return (decode state, immutable snapshot for ids[:-1], actual reuse)."""
        raise NotImplementedError

    def step(self, batch):
        """Return one text fragment per Request in order, or None for EOS."""
        raise NotImplementedError

    def release(self, request):
        """Free per-request state on any terminal outcome."""


class MockBackend(Backend):
    def __init__(self, delay=0.005):
        self.delay = delay

    def encode(self, request):
        prompt = request.prompt
        if request.chat:
            prompt = ''.join(m['role'] + '\n' + m['content'] + '\n' for m in prompt)
            prompt += 'assistant\n'
        return tuple(prompt.encode())

    def prefill(self, request, ids, snapshot, matched):
        prefix = snapshot[:matched] if snapshot is not None else ()
        return ids[-1], prefix + ids[matched:-1], len(prefix)

    def step(self, batch):
        time.sleep(self.delay)
        return [chr(97 + (r.state + r.generated) % 26) for r in batch]


def load_backend(name, factory, model):
    if name == 'mock':
        return MockBackend()
    if not factory:
        raise ValueError('cuda, cpu and cluster require --adapter module:factory')
    module, attr = factory.split(':', 1)
    return getattr(importlib.import_module(module), attr)(backend=name, model=model)


class Scheduler:
    def __init__(self, backend, model='nabi', batch_size=8, cache_size=128,
                 ttft_ms=250, max_pending=256):
        if min(batch_size, ttft_ms, max_pending) < 1 or cache_size < 0:
            raise ValueError('invalid scheduler limits')
        self.backend = backend
        self.model = model
        self.batch_size = batch_size
        self.max_pending = max_pending
        self.target = ttft_ms / 1000
        self.cache = PrefixRadix(cache_size)
        self.cv = threading.Condition()
        self.pending = []
        self.active = []
        self.live = {}
        self.stats = Counter(dict.fromkeys((
            'submitted_total completed_total cancelled_total failed_total '
            'prefix_lookups_total prefix_hits_total cached_tokens_total '
            'prompt_tokens_total generated_tokens_total batches_total '
            'peak_batch_size ttft_seconds_sum ttft_seconds_count ttft_misses_total'
        ).split(), 0))
        self.closed = False
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def submit(self, prompt, limit=16, chat=False, priority=0, options=None):
        with self.cv:
            if self.closed or len(self.pending) >= self.max_pending:
                raise RuntimeError('scheduler unavailable or queue full')
            rid = ('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex
            req = Request(rid, prompt, chat, limit, priority, options or {})
            self.live[rid] = req
            self.pending.append(req)
            self.stats['submitted_total'] += 1
            self.cv.notify()
            return req

    def cancel(self, rid):
        with self.cv:
            req = self.live.get(rid)
            if req is None:
                return False
            req.cancelled.set()
            if req in self.pending:
                self._finish(req, 'cancelled')
            return True

    def close(self):
        with self.cv:
            self.closed = True
            for rid in list(self.live):
                self.cancel(rid)
            self.cv.notify_all()
        self.worker.join()
        self.cache = PrefixRadix(self.cache.capacity)

    def metrics(self):
        with self.cv:
            values = dict(self.stats, queued=len(self.pending), active=len(self.active))
            values['prefix_hit_rate'] = values['prefix_hits_total'] / max(
                1, values['prefix_lookups_total'])
            return values

    def _finish(self, req, reason):
        with self.cv:
            if req.cancelled.is_set():
                reason = 'cancelled'
            del self.live[req.id]
            (self.active if req in self.active else self.pending).remove(req)
        if req.ready:
            try:
                self.backend.release(req)
            except Exception:
                reason = 'failed'
            finally:
                req.state = None
        with self.cv:
            outcome = 'completed' if reason in ('length', 'stop') else reason
            self.stats[outcome + '_total'] += 1
            req.events.put(('end', reason))

    def _prepare(self, req):
        ids = tuple(self.backend.encode(req))
        if not ids:
            raise ValueError('empty token sequence')
        req.prompt_tokens = len(ids)
        key = ids[:-1]
        snapshot, matched = self.cache.lookup(key)
        req.state, saved, used = self.backend.prefill(req, ids, snapshot, matched)
        req.ready = True
        if not isinstance(used, int) or not 0 <= used <= matched:
            raise ValueError('invalid reuse count')
        req.cached = used
        self.cache.put(key, saved)
        with self.cv:
            self.stats.update(prefix_lookups_total=1, prefix_hits_total=int(used > 0),
                              cached_tokens_total=used, prompt_tokens_total=len(ids))

    def _deadline(self, req):
        # Priority shifts the first-token deadline by at most one target interval.
        return req.submitted + self.target * (1 - req.priority / 10)

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.live or self.closed)
                if not self.live:
                    return
                self.pending.sort(key=self._deadline)
                while self.pending and len(self.active) < self.batch_size:
                    self.active.append(self.pending.pop(0))
                current = list(self.active)
            for req in current:
                if not req.ready and not req.cancelled.is_set():
                    try:
                        self._prepare(req)
                    except Exception:
                        self._finish(req, 'failed')
            # Another prefill may have blocked while an earlier slot was cancelled.
            batch = []
            for req in list(self.active):
                if req.cancelled.is_set():
                    self._finish(req, 'cancelled')
                else:
                    batch.append(req)
            if not batch:
                continue
            try:
                parts = list(self.backend.step(batch))
                if len(parts) != len(batch) or any(
                        p is not None and not isinstance(p, str) for p in parts):
                    raise ValueError('invalid backend batch')
            except Exception:
                for req in batch:
                    self._finish(req, 'failed')
                continue
            with self.cv:
                self.stats['batches_total'] += 1
                self.stats['peak_batch_size'] = max(len(batch), self.stats['peak_batch_size'])
            for req, part in zip(batch, parts):
                with self.cv:
                    if part is not None and not req.cancelled.is_set():
                        if not req.generated:
                            elapsed = time.monotonic() - req.submitted
                            self.stats.update(ttft_seconds_count=1, ttft_seconds_sum=elapsed,
                                              ttft_misses_total=int(elapsed > self.target))
                        req.generated += 1
                        self.stats['generated_tokens_total'] += 1
                        req.events.put(('token', part))
                        if req.generated < req.limit:
                            continue
                self._finish(req, 'stop' if part is None else 'length')


def completion(req, model, text, reason, stream):
    choice = dict(index=0, finish_reason=reason)
    if req.chat:
        if stream:
            choice['delta'] = ({'role': 'assistant'} if text is None else
                               {} if reason else {'content': text})
        else:
            choice['message'] = dict(role='assistant', content=text)
    else:
        choice.update(text=text, logprobs=None)
    kind = 'text_completion'
    if req.chat:
        kind = 'chat.completion.chunk' if stream else 'chat.completion'
    result = dict(id=req.id, object=kind, created=req.created, model=model, choices=[choice])
    if not stream:
        result['usage'] = dict(prompt_tokens=req.prompt_tokens, completion_tokens=req.generated,
                               total_tokens=req.prompt_tokens + req.generated,
                               prompt_tokens_details=dict(cached_tokens=req.cached))
    return result


def validate(body, model, chat):
    if not isinstance(body, dict) or body.get('model', model) != model:
        raise ValueError('expected an object with a served model')
    limit = body.get('max_completion_tokens', body.get('max_tokens', 16))
    priority = body.get('priority', 0)
    stream = body.get('stream', False)
    if type(limit) is not int or not 1 <= limit <= 8192:
        raise ValueError('token limit must be an integer in [1, 8192]')
    if type(priority) is not int or not -10 <= priority <= 10:
        raise ValueError('priority must be an integer in [-10, 10]')
    if type(stream) is not bool or body.get('n', 1) != 1:
        raise ValueError('expected boolean stream and n=1')
    prompt = body.get('messages' if chat else 'prompt')
    if chat:
        if not isinstance(prompt, list) or not prompt or any(
                not isinstance(m, dict) or not isinstance(m.get('role'), str)
                or not isinstance(m.get('content'), str) for m in prompt):
            raise ValueError('expected messages with string role and content')
    elif not isinstance(prompt, str) or not prompt:
        raise ValueError('expected a nonempty string prompt')
    return prompt, limit, priority, stream


class Handler(BaseHTTPRequestHandler):
    @property
    def scheduler(self):
        return self.server.scheduler

    def reply(self, status, body):
        metrics = isinstance(body, str)
        data = (body if metrics else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'text/plain; version=0.0.4' if metrics else 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, dict(error=dict(message=message, type=(
            'server_error' if status >= 500 else 'invalid_request_error'))))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/health':
            ok = self.scheduler.worker.is_alive() and not self.scheduler.closed
            self.reply(200 if ok else 503, dict(status='ok' if ok else 'unavailable'))
        elif path == '/v1/models':
            self.reply(200, dict(object='list', data=[dict(
                id=self.scheduler.model, object='model', created=0, owned_by='nabi')]))
        elif path == '/metrics':
            self.reply(200, ''.join(f'nabi_{k} {v}\n' for k, v in self.scheduler.metrics().items()))
        else:
            self.error(404, 'unknown endpoint')

    def do_DELETE(self):
        path = urlsplit(self.path).path
        if path.startswith('/v1/requests/') and self.scheduler.cancel(path.split('/', 3)[3]):
            self.reply(200, dict(cancelled=True))
        else:
            self.error(404, 'unknown request')

    def sse(self, data):
        payload = data if isinstance(data, str) else json.dumps(data)
        self.wfile.write(f'data: {payload}\n\n'.encode())
        self.wfile.flush()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ('/v1/chat/completions', '/v1/completions'):
            return self.error(404, 'unknown endpoint')
        chat = path == '/v1/chat/completions'
        model = self.scheduler.model
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 1048576:
                return self.error(413, 'expected a body of at most 1 MiB')
            body = json.loads(self.rfile.read(size))
            prompt, limit, priority, stream = validate(body, model, chat)
            options = {k: v for k, v in body.items() if k not in (
                'prompt', 'messages', 'model', 'stream', 'priority', 'max_tokens',
                'max_completion_tokens', 'n')}
            req = self.scheduler.submit(prompt, limit, chat, priority, options)
        except (ValueError, RecursionError) as exc:
            return self.error(400, str(exc))
        except RuntimeError as exc:
            return self.error(503, str(exc))
        try:
            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('X-Request-Id', req.id)
                self.end_headers()
                if chat:
                    self.sse(completion(req, model, None, None, True))
            output = []
            while True:
                if select.select([self.connection], [], [], 0)[0]:
                    if not self.connection.recv(1, socket.MSG_PEEK):
                        return
                try:
                    kind, value = req.events.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind == 'token':
                    if stream:
                        self.sse(completion(req, model, value, None, True))
                    else:
                        output.append(value)
                    continue
                if stream:
                    if value == 'failed':
                        self.sse(dict(error=dict(message='backend failed', type='server_error')))
                    else:
                        self.sse(completion(req, model, '', value, True))
                    self.sse('[DONE]')
                elif value == 'failed':
                    self.error(500, 'backend failed')
                else:
                    self.reply(200, completion(req, model, ''.join(output), value, False))
                return
        except OSError:
            pass
        finally:
            self.scheduler.cancel(req.id)


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, address, scheduler):
        self.scheduler = scheduler
        super().__init__(address, Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--model', default='nabi')
    parser.add_argument('--backend', choices=['mock', 'cuda', 'cpu', 'cluster'], default='mock')
    parser.add_argument('--adapter', help='module:factory called with backend= and model=')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cache-size', type=int, default=128)
    parser.add_argument('--ttft-ms', type=int, default=250)
    args = parser.parse_args()
    backend = load_backend(args.backend, args.adapter, args.model)
    scheduler = Scheduler(backend, args.model, args.batch_size, args.cache_size, args.ttft_ms)
    try:
        with Server((args.host, args.port), scheduler) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.close()


if __name__ == '__main__':
    main()
