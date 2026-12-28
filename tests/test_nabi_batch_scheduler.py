"""Offline scheduler and loopback HTTP tests using only the standard library."""
import concurrent.futures
import http.client
import json
import random
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import nabi_batch_scheduler as api


def drain(req):
    output = []
    while True:
        kind, data = req.events.get(timeout=3)
        if kind == 'end':
            return ''.join(output), data
        output.append(data)


class Gate(api.MockBackend):
    def __init__(self):
        super().__init__(0)
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.batches = []
        self.released = []

    def step(self, batch):
        self.batches.append([r.prompt for r in batch])
        self.entered.set()
        if not self.resume.wait(3):
            raise TimeoutError
        return super().step(batch)

    def release(self, req):
        self.released.append(req.prompt)


class SchedulerTests(unittest.TestCase):
    def test_radix_against_longest_prefix_oracle(self):
        rng = random.Random(42)
        cache = api.PrefixRadix(10)
        for _ in range(1000):
            key = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 12)))
            snapshot, count = cache.lookup(key)
            expected = max((n for other in cache.entries for n in range(len(key)+1)
                            if key[:n] == other[:n]), default=0)
            self.assertEqual(count, expected)
            if count:
                self.assertEqual(snapshot[:count], key[:count])
            cache.put(key, key)
            self.assertLessEqual(len(cache.entries), 10)

    def test_lru_and_disabled(self):
        cache = api.PrefixRadix(2)
        cache.put((1,), 'one')
        cache.put((2,), 'two')
        self.assertEqual(cache.lookup((1, 3)), ('one', 1))
        cache.put((3,), 'three')
        self.assertEqual(cache.lookup((2,)), (None, 0))
        disabled = api.PrefixRadix(0)
        disabled.put((1,), 'ignored')
        self.assertEqual(disabled.lookup((1,)), (None, 0))

    def gated(self, size=2, **kwargs):
        b = Gate()
        s = api.Scheduler(b, batch_size=size, **kwargs)
        self.addCleanup(s.close)
        self.addCleanup(b.resume.set)
        first = s.submit('first', 3)
        self.assertTrue(b.entered.wait(2))
        return s, b, first

    def test_continuous_refill_and_priority(self):
        s, b, first = self.gated()
        low = s.submit('low', 1, priority=-5)
        high = s.submit('high', 1, priority=5)
        b.resume.set()
        for req in (first, low, high):
            self.assertEqual(drain(req)[1], 'length')
        self.assertEqual(b.batches, [['first'], ['first', 'high'], ['first', 'low']])
        self.assertEqual(s.metrics()['ttft_seconds_count'], 3)
        high.submitted = low.submitted + 3 * s.target
        self.assertLess(s._deadline(low), s._deadline(high))

    def test_cancel_pending_and_inflight(self):
        s, b, first = self.gated(1, max_pending=1)
        queued = s.submit('queued')
        with self.assertRaises(RuntimeError):
            s.submit('overflow')
        self.assertTrue(s.cancel(queued.id))
        self.assertEqual(drain(queued), ('', 'cancelled'))
        self.assertFalse(s.cancel(queued.id))
        self.assertTrue(s.cancel(first.id))
        b.resume.set()
        self.assertEqual(drain(first), ('', 'cancelled'))
        self.assertEqual(b.released, ['first'])
        self.assertEqual(s.metrics()['cancelled_total'], 2)

    def test_cancel_during_another_prefill(self):
        s, b, first = self.gated()
        entered = threading.Event()
        resume = threading.Event()
        self.addCleanup(resume.set)
        original = b.prefill

        def prefill(*args):
            entered.set()
            if not resume.wait(3):
                raise TimeoutError
            return original(*args)

        b.prefill = prefill
        second = s.submit('second', 1)
        b.resume.set()
        self.assertTrue(entered.wait(2))
        s.cancel(first.id)
        resume.set()
        self.assertEqual(drain(first)[1], 'cancelled')
        self.assertEqual(drain(second)[1], 'length')
        self.assertEqual(b.batches, [['first'], ['second']])

    def test_shutdown(self):
        s = api.Scheduler(api.MockBackend())
        req = s.submit('close', 8192)
        s.close()
        self.assertEqual(drain(req)[1], 'cancelled')
        self.assertFalse(s.worker.is_alive())
        with self.assertRaises(RuntimeError):
            s.submit('late')

    def test_backend_declines_reuse_and_eos(self):
        class Cold(api.MockBackend):
            def prefill(self, req, ids, snapshot, matched):
                return None, ids[:-1], 0

            def step(self, batch):
                return [None] * len(batch)

        s = api.Scheduler(Cold())
        self.addCleanup(s.close)
        for _ in range(2):
            self.assertEqual(drain(s.submit('same')), ('', 'stop'))
        self.assertEqual(s.metrics()['prefix_hits_total'], 0)

    def test_backend_hooks(self):
        for name in ('cuda', 'cpu', 'cluster'):
            with self.assertRaises(ValueError):
                api.load_backend(name, None, 'model')
            with patch.object(api, 'MockBackend') as factory:
                api.load_backend(name, 'nabi_batch_scheduler:MockBackend', 'model')
                factory.assert_called_once_with(backend=name, model='model')


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.backend = api.MockBackend(0.003)
        self.s = api.Scheduler(self.backend, batch_size=4)
        self.addCleanup(self.s.close)
        server = api.Server(('127.0.0.1', 0), self.s)
        self.address = server.server_address
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def open(self, path, body=None, method=None):
        conn = http.client.HTTPConnection(*self.address, timeout=4)
        conn.request(method or ('GET' if body is None else 'POST'), path,
                     None if body is None else json.dumps(body))
        response = conn.getresponse()
        conn.close()
        return response

    def call(self, path, body=None, status=200, method=None):
        with self.open(path, body, method) as response:
            data = response.read()
            self.assertEqual(response.status, status, data)
            return data.decode() if path == '/metrics' else json.loads(data)

    def metrics(self):
        return {k: float(v) for k, v in (
            line.split() for line in self.call('/metrics').splitlines())}

    def test_metadata_validation_and_recovery(self):
        self.assertEqual(self.call('/health')['status'], 'ok')
        self.assertEqual(self.call('/v1/models')['data'][0]['id'], 'nabi')
        for body in ({}, {'prompt': 'a', 'max_tokens': True}, {'prompt': 'a', 'priority': 11},
                     {'prompt': 'a', 'model': 'wrong'}, {'prompt': ['bad']}):
            self.assertIn('error', self.call('/v1/completions', body, 400))
        self.call('/v1/chat/completions', {'messages': [{}]}, 400)
        self.call('/unknown', status=404)
        with patch.object(self.backend, 'step', side_effect=ValueError):
            self.call('/v1/completions', {'prompt': 'abc'}, 500)
        self.call('/v1/completions', {'prompt': 'abc', 'max_tokens': 1})
        self.assertEqual(self.metrics()['nabi_failed_total'], 1)

    def test_adapter_options_and_prefill_failure(self):
        original = self.backend.prefill
        seen = []

        def prefill(req, *args):
            seen.append(req.options)
            if req.prompt == 'bad':
                raise ValueError
            return original(req, *args)

        with patch.object(self.backend, 'prefill', side_effect=prefill):
            self.call('/v1/completions', dict(prompt='bad'), 500)
            self.call('/v1/completions', dict(prompt='ok', temperature=0, seed=42,
                                              max_completion_tokens=1))
        self.assertEqual(seen, [{}, {'temperature': 0, 'seed': 42}])
        self.assertEqual(self.metrics()['nabi_generated_tokens_total'], 1)

    def test_radix_hit_rate_and_usage(self):
        for prompt, cached in [('abcde', 0), ('abXYZ', 2), ('abcde', 4), ('z', 0)]:
            result = self.call('/v1/completions', dict(prompt=prompt, max_tokens=2))
            usage = result['usage']
            self.assertEqual(usage['prompt_tokens_details']['cached_tokens'], cached)
            self.assertEqual(usage['total_tokens'], len(prompt) + 2)
        metrics = self.metrics()
        self.assertEqual(metrics['nabi_prefix_hit_rate'], .5)
        self.assertEqual(metrics['nabi_cached_tokens_total'], 6)
        self.assertEqual(metrics['nabi_generated_tokens_total'], 8)
        self.assertEqual(metrics['nabi_ttft_seconds_count'], 4)
        self.assertGreater(metrics['nabi_ttft_seconds_sum'], 0)

    def test_concurrent_requests(self):
        def send(i):
            return self.call('/v1/completions', dict(prompt=f'common{i}', max_tokens=12))
        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            results = list(pool.map(send, range(10)))
        self.assertEqual(len({r['id'] for r in results}), 10)
        for i, result in enumerate(results):
            text = result['choices'][0]['text']
            self.assertEqual(text, ''.join(chr(97 + (48+i+j) % 26) for j in range(12)))
        stats = self.metrics()
        self.assertTrue(2 <= stats['nabi_peak_batch_size'] <= 4)
        self.assertEqual(stats['nabi_completed_total'], 10)
        self.assertEqual(stats['nabi_active'], 0)

    def test_stream_matches_full(self):
        for path, body in [('/v1/completions', dict(prompt='test')),
                           ('/v1/chat/completions', dict(messages=[dict(role='user', content='hi')]))]:
            body['max_tokens'] = 4
            full = self.call(path, body)['choices'][0]
            with self.open(path, dict(body, stream=True)) as response:
                self.assertEqual(response.getheader('Content-Type'), 'text/event-stream')
                lines = [line[6:].strip() for line in response if line.startswith(b'data: ')]
                self.assertEqual(lines.pop(), b'[DONE]')
                chunks = [json.loads(line) for line in lines]
                self.assertEqual({c['id'] for c in chunks}, {response.getheader('X-Request-Id')})
                choices = [c['choices'][0] for c in chunks]
                self.assertEqual(choices.pop()['finish_reason'], 'length')
                if 'messages' in body:
                    self.assertEqual(choices.pop(0)['delta']['role'], 'assistant')
                    self.assertEqual(''.join(c['delta']['content'] for c in choices),
                                     full['message']['content'])
                else:
                    self.assertEqual(''.join(c['text'] for c in choices), full['text'])
                self.assertEqual(len(choices), 4)

    def test_delete_mid_stream(self):
        with self.open('/v1/completions', dict(prompt='x', stream=True, max_tokens=8192)) as r:
            path = '/v1/requests/' + r.getheader('X-Request-Id')
            self.assertIn(b'text', r.readline())
            self.assertTrue(self.call(path, method='DELETE')['cancelled'])
            tail = r.read()
            self.assertIn(b'"cancelled"', tail)
            self.assertTrue(tail.endswith(b'data: [DONE]\n\n'))
        self.call(path, status=404, method='DELETE')
        self.assertEqual(self.metrics()['nabi_cancelled_total'], 1)

    def test_disconnect(self):
        with self.open('/v1/completions', dict(prompt='x', stream=True, max_tokens=8192)) as r:
            r.readline()
        deadline = time.monotonic() + 2
        while not self.s.metrics()['cancelled_total'] and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.s.metrics()['cancelled_total'], 1)


if __name__ == '__main__':
    unittest.main()
