"""End-to-end test of connectome-web against a mock of the Anthropic Messages API, through the app's
own HTTP API: a long chat in a small window, then a fork and more chat in the fork. Replies stream:
the mock sends server-sent events, chunked or until the close, and the page gets each piece of text
and reasoning as it comes, the same as the log then holds. The mock serves
HTTPS with a certificate from a CA made for the test, which the app trusts through --ca, and plain
HTTP on a second port. The mock rejects
any request the API would (a body not sent in chunks, roles that don't alternate or don't start and end
with the user, empty content or blank text, more than four cache breakpoints) and answers chat turns
and memory requests. Checked: every chat turn gets its reply; memories form and the context comes
to show them; the context stays within the window; the fork shares its parent's messages through the
fork point, and its settings are its parent's; a provider saved from the page, and a model a session
picks, reach the API, the key never the page or a session's file, in a file only its user can read,
and the models it lists (each once) stay as they are when it's saved without them; a provider is
deleted, unless new sessions start on it;
a session without settings says so, and one whose provider has gone shows its settings and takes
another; a reply whose stream is cut off once its text came keeps what came, in the log, its turn
ending with why, where a request that fails before any of its reply comes is tried again; a turn on a log the library
can't read fails, and the session goes on once it's mended; a fork onto a session there is is refused;
a session's settings refuse a provider there isn't, a workspace that isn't a directory and a new
merge_threshold once memories have merged; a session that calls bash after losing its workspace
gets a failed call, the request still declaring bash; a turn continues without a message, a reply
cut short going on from its text and a turn whose request failed answering the message it had;
another site's page can't change the settings; a server whose certificate names another
host gets nothing; the model's tool calls, through MCP servers, get their results and form
memories; the app's peak memory doesn't grow with the contexts it streams; and in a window too
small for a memory no merge has taken on each layer and the tail, the oldest of them merge across
layers (lifted), and every turn still gets its reply. In a channel, each post, the user's or a
session's (message_channel), goes to the sessions there with inputs on but its poster. On a board,
sessions work on tasks as files, and a task's owner hears when it's handed to them or commented on.
Through the gateway, a request goes upstream as it came, but for this connection's headers, and its
answer streams back as it comes, the exchange recorded without credentials. A Claude Code session
(a fake one, fake_claude.py) takes its turns in Claude Code, in its sandbox, through the gateway,
the page asking before its calls; and a long one's requests fold there, to a model that refuses
reasoning whose conversation changed. Pages hear each memory's request as it goes (its prefill, then
its reasoning and its text, with their tokens, and which of those due it is), and a page that comes
in during one hears at once where it is.

The parts (the chat, the tool calls, the large contexts, the companion, the lifted memories, the
channels, the boards, the gateway, Claude Code, its fold, splicing, moved forks, messages queued
during a call, a memory's progress, a session's prompt kept) run at once, in processes of their own, each with its own mock; the first to fail stops the rest.

    python3 tests/test_app.py [turns]
"""
import base64
import datetime
import hashlib
import itertools
import http.client
import json
import multiprocessing
import os
import queue
import random
import re
import signal
import ssl
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = Path(os.environ.get('CONNECTOME_WEB') or HERE.parent / 'target' / 'release' / 'connectome-web')   # CONNECTOME_WEB: test that build instead
WINDOW = 8000
JOBS = 658   # the tokens the job tools' definitions add to every request, which the windows below were sized without
LIFTED = 4300 + JOBS   # lifted's window: without lifting, its context stops fitting by the 31st turn
seen = {'folds': {}, 'costs': {}, 'prompts': {}, 'calls': [], 'forming': False, 'prefills': 0, 'prefilled': [], 'failed': [], 'model': None, 'chat': 0, 'memory': 0, 'bytes': 0, 'largest': 0, 'problems': [], 'key': None, 'thought': 0, 'results': [], 'tool memories': 0, 'events': [], 'asked': [], 'limit': None, 'requests': [], 'retries': [], 'running': [], 'cut': [], 'planned': {}, 'passbacks': 0, 'forgetful': False, 'long-winded': False, 'memory max': [], 'heads': [], 'statuses': []}
PONDERED = 'I weighed what this stretch should keep. '   # what a memory's summarizer thinks first: never sent again
CIRCLE = ''.join(chr(0x4E00 + i * 7919 % 20000) for i in range(500))   # 1.5 KB of 500 distinct three-byte characters, so the stretch a loop is checked by starts inside one


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        """A SearXNG server's JSON search: two pages for a query, 25 for 'many' (a query of 'no json'
        as a server whose settings.yml doesn't allow JSON answers it). The path is the request line's:
        http.server collapses a leading // in self.path, which a real server may not."""
        url = urllib.parse.urlparse(self.requestline.split()[1])
        asked = urllib.parse.parse_qs(url.query)
        if url.path != '/search' or asked.get('format') != ['json'] or asked['q'] == ['no json']:
            return self.answer(403, {'error': 'forbidden'})
        seen['searched'] = asked['q'][0]
        many = [{'title': f'Page {n}', 'url': f'https://example.com/{n}', 'content': '', 'publishedDate': None} for n in range(25)]
        self.answer(200, {'query': asked['q'][0], 'results': many if asked['q'] == ['many'] else [
            {'title': 'Bees', 'url': 'https://example.com/bees', 'content': f'All about {asked["q"][0]}. ', 'publishedDate': '2026-07-27T00:00:00'},
            {'title': 'Wasps', 'url': 'https://example.com/wasps', 'content': 'Less about bees.', 'publishedDate': None}]})

    def do_POST(self):
        if self.path == '/kv/splice':
            return self.splice()
        if self.path.startswith('/v1/jwts'):
            return self.jwt()
        if self.path != '/v1/messages':
            return self.problem(f'no endpoint {self.path}')
        if self.headers.get('transfer-encoding') != 'chunked':
            return self.problem('the body was not sent in chunks')
        body = b''
        while (size := int(self.rfile.readline().split(b';')[0], 16)):
            body += self.rfile.read(size)
            self.rfile.readline()
        self.rfile.readline()
        seen['bytes'] += len(body)
        seen['key'] = self.headers.get('x-api-key')
        seen['model'] = json.loads(body).get('model')
        seen['largest'] = max(seen['largest'], len(body))
        request = json.loads(body)
        if problem := invalid(request):
            return self.problem(problem)
        if seen.get('wire') is not None:                                # the requests and splices in order, where a part asks
            seen['wire'].append(('messages', request))
        seen['prefills'] += request['messages'][-1]['role'] == 'assistant'
        if request.get('stream') is not True:
            return self.problem('the request did not ask for a stream')
        prompt = tokens(body, request)
        if seen['limit'] and not request.get('tool_choice') and prompt + request['max_tokens'] > seen['limit']:
            return self.problem(f'prompt is too long: {prompt} tokens and {request["max_tokens"]} to answer in a window of {seen["limit"]}')
        messages = request['messages']
        seen['requests'].append((request.get('system') or '', [t['name'] for t in request.get('tools') or []]))
        spoken = lambda m: [b.get('text', '') for b in m['content'] if b['type'] == 'text' and not b['text'].startswith((CONTEXT_SAYS, CHANGES_SAY))]   # what's said, not the context message
        last = ' '.join(spoken(messages[-1]))
        last = re.sub(r'^\s*\S+ (?:ended its turn|sends you a message while it works|asks you, and waits for your answer):\n\n', '', last)   # from a session's partner: what it says
        last = re.sub(r'^\s*(?:\S+|The user) posted in #\S+:\n\n([\s\S]*)\n\n\(To reply in #\S+, use message_channel [^\n]*\)(?:\n\nAbout #\S+: [\s\S]*)?$', r'\1', last)   # a post in a channel: what it says
        results = [b for b in messages[-1]['content'] if b['type'] == 'tool_result']
        asked = next(' '.join(spoken(m)) for m in reversed(messages) if m['role'] == 'user' and spoken(m))
        stop = 'end_turn'
        memory = 'memory' in last and ('Write the memory' in last or 'consolidate' in last)
        if not memory:                                              # whether each chat request shows the context message (a memory's needn't)
            seen.setdefault('contexted', []).append(CONTEXT_SAYS in json.dumps(messages))
        if last.strip() and not memory:                             # a turn told to use tools forever goes on as its message folds away
            seen['forever'] = 'forever' in last
        if 'circles between calls' in asked:                       # by request: a loop, a call, two loops, an answer
            seen['chat'] += 1
            seen['between'] = seen.get('between', -1) + 1
            looping, calling = {'type': 'thinking', 'thinking': CIRCLE * 6, 'signature': 'c2ln'}, {'type': 'tool_use', 'id': 'between-1', 'name': 'bash', 'input': {'command': 'true'}}
            blocks = [[looping], [calling], [looping], [looping], [{'type': 'text', 'text': 'Done circling.'}]][seen['between']]
            stop = 'tool_use' if blocks == [calling] else stop
        elif messages[-1]['role'] == 'assistant':                  # a reply cut short, which this one goes on from
            seen['chat'] += 1
            seen['prefilled'].append(messages[-1]['content'])
            blocks = [{'type': 'thinking', 'thinking': CIRCLE * 6, 'signature': 'c2ln'}] if 'in circles for good' in asked else [{'type': 'text', 'text': ' and so the story ends.'}]
        elif 'fail once' in last and last not in seen['failed']:          # a failure that may pass: tried again
            seen['failed'].append(last)
            return self.answer(529, {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}})
        elif 'refuse once' in last and last not in seen['failed']:        # one that won't
            seen['failed'].append(last)
            return self.answer(400, {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Refused'}})
        elif last.startswith('echo '):                             # the message back, as the reply
            seen['chat'] += 1
            blocks = [{'type': 'text', 'text': last[len('echo '):]}]
        elif 'think in circles' in last:                           # reasoning that goes round the same 1.5 KB six times
            seen['chat'] += 1
            blocks = [{'type': 'thinking', 'thinking': CIRCLE * 6, 'signature': 'c2ln'}, {'type': 'text', 'text': 'Out of the circle.'}]
        elif last.startswith('think '):                            # the message back as reasoning, then an answer (cut off, if it says so)
            seen['chat'] += 1
            blocks = [{'type': 'thinking', 'thinking': last[len('think '):], 'signature': 'c2ln'}, {'type': 'text', 'text': 'Thought it through.'}]
        elif 'a long story' in last:
            seen['chat'] += 1
            blocks, stop = [{'type': 'text', 'text': 'Once upon a time'}], 'max_tokens'
        elif memory and seen.get('memory fails once'):              # a failure that may pass, once: the memory's request is tried again
            seen['memory fails once'] = False
            return self.answer(529, {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}})
        elif 'memory' in last and ('Write the memory' in last or 'consolidate' in last) and seen['forgetful']:   # memories down, at once
            return self.answer(400, {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'No memories today'}})
        elif 'memory' in last and ('Write the memory' in last or 'consolidate' in last):
            if request.get('tools') and request.get('tool_choice') != {'type': 'none'}:
                return self.problem(f'a memory request may call tools: tool_choice {request.get("tool_choice")}')
            seen['memory'] += 1
            seen['memory max'].append(request.get('max_tokens'))
            seen['tool memories'] += any(b['type'] == 'tool_use' for m in messages for b in m['content'])
            blocks = [{'type': 'thinking', 'thinking': PONDERED * 40, 'signature': 'bWVt'}, {'type': 'text', 'text': f'I remember stretch {seen["memory"]}: the user talked about ' + ' '.join(['things'] * 60)}]
            if seen['long-winded']:                                # its tokens run out while it thinks
                blocks, stop = blocks[:1], 'max_tokens'
        elif 'use tools' in last or last.startswith('call ') or results and seen.get('forever'):
            seen['chat'] += 1
            seen['results'].append(results)
            calls = json.loads(last[5:]) if last.startswith('call ') else [['add', {'a': 2, 'b': 3}]] if results else \
                [['add', {'a': 2, 'b': 3}], ['fail', {}], ['picture', {}], ['nope', {}]]
            blocks = [{'type': 'text', 'text': 'Calling tools.'}] + [{'type': 'tool_use', 'id': f'call{seen["chat"]}-{k}', 'name': name, 'input': args}
                                                                   for k, (name, args) in enumerate(calls)]
            if 'reasoned' in last:                                 # reasoning first, which must come back with the calls (thinking mode)
                planned = {'type': 'thinking', 'thinking': f'Planning the calls of reply {seen["chat"]}.', 'signature': f'c2ln{seen["chat"]}'}
                seen['planned'][f'call{seen["chat"]}-0'] = planned
                blocks.insert(0, planned)
            stop = 'tool_use'
        else:
            seen['chat'] += 1
            if results:
                seen['results'].append(results)
            blocks = [{'type': 'thinking', 'thinking': 'Let me think about it.', 'signature': 'c2ln'}] * (seen['chat'] % 4 == 0) \
                + [{'type': 'text', 'text': f'Reply {seen["chat"]}: ' + ' '.join(['words'] * 80)}]
        if 'wren-' in json.dumps(messages):   # the headed session's: what it starts with, and whether it folded
            seen['heads'].append((memory, ' '.join(spoken(messages[0])), 'your own compressed memory' in json.dumps(messages)))
        cut = 'cut off once' in last and last not in seen['cut']
        seen['cut'] += [last] * cut
        held = memory and seen.get('held')                       # a memory's request waits where the test lets it go on: before its reply, and amid its reasoning
        if held:
            held.get()
        self.stream(blocks, prompt, 0.25 if 'slowly' in last else 0.01 if memory else 0, stop, cut, held)   # a memory takes a moment, as a page may see

    def splice(self):
        """A KV splice (KV-SPLICE.md), its pieces all placed, or, while seen says the splicer is down,
        an error."""
        call = json.loads(self.rfile.read(int(self.headers['content-length'])))
        seen['wire'].append(('splice', call))
        if seen.get('splice down'):
            return self.answer(500, {'error': 'the splicer is down'})
        self.answer(200, {'built': 100, 'prefix': 40, 'copied': 50, 'prefilled': 10, 'pieces': [{'placed': True}] * len(call['pieces']), 't_ms': 3})

    def stream(self, blocks, input_tokens, pause, stop, cut=False, held=None):
        """The reply as server-sent events, its text in five pieces `pause` seconds apart and a tool
        call's input in three, the same, the stream ending there if `cut`, and waiting after its
        reasoning's second piece for `held` if given; chunked or until the close, by turns."""
        chunked = (seen['chat'] + seen['memory']) % 2 == 0
        self.protocol_version = 'HTTP/1.1' if chunked else 'HTTP/1.0'
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        if chunked:
            self.send_header('transfer-encoding', 'chunked')
        self.end_headers()

        def event(kind, **fields):
            data = f'event: {kind}\ndata: {json.dumps({"type": kind, **fields})}\n\n'.encode()
            self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n' if chunked else data)
            self.wfile.flush()
        prompt = {'input_tokens': input_tokens - input_tokens // 3, 'cache_read_input_tokens': input_tokens // 3}   # a third of it cached
        event('message_start', message={'type': 'message', 'role': 'assistant', 'content': [], 'usage': {'input_tokens': 0, 'output_tokens': 0} if chunked else {**prompt, 'output_tokens': 1}})
        for i, block in enumerate(blocks):
            if block['type'] == 'tool_use':
                event('content_block_start', index=i, content_block={**block, 'input': {}})
                text = json.dumps(block['input'])
                for k in range(3):
                    time.sleep(pause)
                    event('content_block_delta', index=i, delta={'type': 'input_json_delta', 'partial_json': text[k * len(text) // 3:(k + 1) * len(text) // 3]})
                event('content_block_stop', index=i)
                continue
            key = 'text' if block['type'] == 'text' else 'thinking'
            event('content_block_start', index=i, content_block={'type': block['type'], key: '', **({'signature': ''} if key == 'thinking' else {})})
            words, n = block[key], len(block[key])
            for k in range(5):
                if held and key == 'thinking' and k == 2:
                    held.get()
                time.sleep(pause)
                event('content_block_delta', index=i, delta={'type': f'{key}_delta', key: words[k * n // 5:(k + 1) * n // 5]})
            if key == 'thinking':
                event('content_block_delta', index=i, delta={'type': 'signature_delta', 'signature': block['signature']})
            event('content_block_stop', index=i)
        if cut:
            return self.wfile.write(b'0\r\n\r\n' if chunked else b'')
        out = sum(len(b.get('text', '')) for b in blocks) // 4
        priced = {} if seen['model'] == 'mock-2' else {'cost': (input_tokens * 3 + out * 15) / 1e6}   # as OpenRouter reports it; mock-2's provider doesn't
        event('message_delta', delta={'stop_reason': stop}, usage={'output_tokens': out, **priced, **(prompt if chunked else {})})   # chunked: the prompt's usage at the end, as OpenRouter has it
        event('message_stop')
        if seen['chat'] % 3 == 0:                          # as OpenRouter ends its streams
            data = b'event: data\ndata: [DONE]\n\n'
            self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n' if chunked else data)
        if chunked:
            self.wfile.write(b'0\r\n\r\n')

    def jwt(self):
        """Speechmatics' temporary keys: one for the API key speech-key, each named by its number."""
        asked = json.loads(self.rfile.read(int(self.headers['content-length'])))
        seen['jwts'] = seen.get('jwts', []) + [(self.path, self.headers.get('authorization'), asked)]
        if self.headers.get('authorization') != 'Bearer speech-key':
            return self.answer(401, {'detail': 'Unauthorized'})
        self.answer(201, {'key_value': f'short-{len(seen["jwts"])}'})

    def problem(self, text):
        seen['problems'].append(text)
        self.answer(400, {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': text}})

    def answer(self, code, value):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def tokens(body, request) -> int:
    """A request's prompt tokens, as its usage reports them: a quarter of its bytes, but 1600 for each
    image, as a screenshot costs (the tool's pictures are a few bytes)."""
    images = [c for m in request['messages'] for b in m['content'] for c in [b, *(b['content'] if isinstance(b.get('content'), list) else [])] if c['type'] == 'image']
    return (len(body) - sum(len(c['source']['data']) for c in images)) // 4 + 1600 * len(images)


def invalid(request) -> str | None:
    """Why the Messages API would reject the request, if it would."""
    messages = request.get('messages') or []
    roles = [m['role'] for m in messages]
    if not messages or roles[0] != 'user' or any(a == b for a, b in zip(roles, roles[1:])):   # one that ends with the assistant goes on from it
        return f'roles {roles}'
    blocks = [b for m in messages for b in m['content']]
    if any(not m['content'] for m in messages) or any(b['type'] == 'text' and not b['text'].strip() for b in blocks):
        return 'empty content or blank text'
    if sum('cache_control' in b for b in blocks) > 4:
        return 'more than four cache breakpoints'
    if not isinstance(request.get('max_tokens'), int) or not request.get('model'):
        return 'no model or max_tokens'
    tools = request.get('tools')
    if any(b['type'] in ('tool_use', 'tool_result') for b in blocks) and not tools:
        return 'tool blocks without tools'
    if tools and not all(t.get('name') and isinstance(t.get('input_schema'), dict) for t in tools):
        return f'a tool without a name or input_schema: {tools}'
    if (request.get('tool_choice') or {'type': 'auto'}).get('type') not in ('auto', 'any', 'none', 'tool'):
        return f'tool_choice {request["tool_choice"]}'
    if PONDERED in json.dumps(messages):
        return 'a memory\'s reasoning went into a request'
    chat = (request.get('tool_choice') or {}).get('type') != 'none'   # a memory's request replays turns without their reasoning
    for m in messages if chat else []:
        planned = [seen['planned'][b['id']] for b in m['content'] if b['type'] == 'tool_use' and b['id'] in seen['planned']]
        if planned and m['content'][0] != planned[0]:
            return f'the reasoning before tool calls didn\'t come back first, as it was: {m["content"][:2]}'
        seen['passbacks'] += bool(planned)
    for m, after in zip(messages, messages[1:] + [{'content': []}]):
        uses, answered = [b['id'] for b in m['content'] if b['type'] == 'tool_use'], [b['tool_use_id'] for b in after['content'] if b['type'] == 'tool_result']
        if sorted(uses) != sorted(answered):
            return f'tool calls {uses} answered by {answered}'
        first = [b['type'] == 'tool_result' for b in m['content']]
        if first != sorted(first, reverse=True):
            return 'tool results after other content'
    return None


def certificates(folder: str) -> tuple[str, str, str]:
    """A CA, and a certificate it issues for localhost: (the CA's PEM, the certificate's, its key's)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    now, name = datetime.datetime.now(datetime.timezone.utc), lambda cn: x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    ca_key, key = ec.generate_private_key(ec.SECP384R1()), ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(name('test CA')).issuer_name(name('test CA')).public_key(ca_key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True).sign(ca_key, hashes.SHA384()))
    cert = (x509.CertificateBuilder().subject_name(name('localhost')).issuer_name(ca.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost')]), critical=False).sign(ca_key, hashes.SHA384()))
    paths = [os.path.join(folder, f) for f in ('ca.pem', 'cert.pem', 'key.pem')]
    for path, data in zip(paths, [ca.public_bytes(serialization.Encoding.PEM), cert.public_bytes(serialization.Encoding.PEM),
                                  key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())]):
        Path(path).write_bytes(data)
    return paths[0], paths[1], paths[2]


def serve(port: int, tls: tuple[str, str] | None = None, handler=Mock) -> ThreadingHTTPServer:
    """The mock on `port`, over TLS 1.3 with (certificate, key) if given."""
    server = ThreadingHTTPServer(('127.0.0.1', port), handler)
    if tls:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(*tls)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def free_port() -> int:
    """A port free now, picked at random below the kernel's ephemeral range (32768 up), which it never
    hands out on its own: a part that stops its app and starts it again on its port keeps it, where a
    port the kernel picked (bind to 0) could go to another part's free_port meanwhile."""
    while True:
        port = random.randrange(20000, 32768)
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue


def fetched(port, path):
    """A GET of `path` as it is, a redirect not followed: its status, headers and body as text."""
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    connection.request('GET', path, headers={'Host': f'127.0.0.1:{port}'})
    response = connection.getresponse()
    body = response.read().decode('utf-8', 'replace')
    connection.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, body


def call(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data, headers={'x-connectome': '1'}), timeout=60) as r:
        return json.loads(r.read())


def launch(root, port, ca, *flags) -> subprocess.Popen:
    """The app on `port`, its sessions in `root`, trusting `ca`, with `flags`, once it answers. What it
    writes goes to ROOT.log beside `root` rather than to a pipe nobody reads, which would stop the app
    once full; an app that stops, or doesn't answer in 10 s, fails the part with what it wrote."""
    log = f'{root}.log'
    with open(log, 'a') as output:   # the app has its own copy of the file
        app = subprocess.Popen([str(APP), '--root', root, '--addr', f'127.0.0.1:{port}', '--ca', ca, '--no-open', *flags], stderr=output)
    for _ in range(200):
        try:
            call(port, '/api/sessions')
            return app
        except OSError:
            if app.poll() is not None:
                break
            time.sleep(0.05)
    app.kill()
    raise SystemExit(f'the app on port {port} never answered; it wrote: {Path(log).read_text()[-2000:]}')


def configure(root, base, window, recent, chunk):
    """settings.json as the app's first run wrote it, edited as a user would: the default provider at
    `base`, and new sessions on the mock's model in `window` tokens, 1000 of them the reply's, folding
    in the band the window gives (fold_above the window less the reply, fold_to config.slack, 10%,
    under that), with `chunk`s and a recent window of `recent` sized for it, and no head."""
    path = Path(root, 'settings.json')
    everything = json.loads(path.read_text())
    preset, config = everything['presets']['default'], everything['presets']['default']['config']
    sizes = (preset['window'], preset['reserve'], preset['fold_above'], preset['fold_to'], config['head_window_tokens'], config['recent_window_tokens'], config['target_chunk_tokens'], config['min_merge_memories'], config['compression_max_tokens'])
    if preset['sandbox'] != sys.platform.startswith('linux') or everything['providers']['default']['models'] != [preset['model']] or sizes != (210000, 30000, 85000, 65000, 10000, 20000, 15000, 3, 20000):
        raise SystemExit(f'a first run wrote {preset["sandbox"]=}, {everything["providers"]["default"]["models"]=} and sizes {sizes}')
    everything['providers']['default']['base'] = base
    preset.update(model='mock', window=window, reserve=1000, fold_above=window - 1000, fold_to=(window - 1000) * 0.9)   # the window's own band
    config.update(head_window_tokens=0, recent_window_tokens=recent, target_chunk_tokens=chunk)
    path.write_text(json.dumps(everything))


def words(message, kind='text'):
    """A logged message's text, or with `kind` thinking its reasoning, from the blocks the page gets."""
    return ''.join(b[kind] for b in message['content'] if b['type'] == kind)


def following(port, name, start=2 ** 62, timeout=10):
    """A page following a session from message `start` (by default the log's end; None, the stream's
    default): the response, and its events as they come, failing once `timeout` seconds pass with none
    (heartbeats aside)."""
    r = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/s/{name}/stream' + ('' if start is None else f'?from={start}'), timeout=timeout)

    def events():
        heard = time.monotonic()
        for line in r:
            if line.strip():
                heard = time.monotonic()
                yield json.loads(line)
            elif time.monotonic() - heard > timeout:
                raise TimeoutError(f'{name}: {timeout} s of heartbeats alone')
    return r, events()


def say(port, name, text, answers=None) -> tuple[str, str, list[float]]:
    """A chat turn as a page following the session has it, or without text one that continues the log,
    until its memories have formed: the reply's text and reasoning, and when each piece of text arrived.
    A call that asks to run gets the answer `answers` has for its tool, else allow. The calls as the
    replies stream them in, each its tool and its input's JSON, go to seen['calls']."""
    pieces, thoughts, times, last, end, logged, calls, heard, after, remembered = [], [], [], {}, {}, 0, [], [], {}, []
    r, events = following(port, name)                                   # no turn here goes 10 s without an event
    with r:
        start, mine = next(events).get('state', {}).get('messages'), False   # the session and its log's length (none if it can't be read)
        job = call(port, f'/api/s/{name}/{"continue" if text is None else "say"}', {'text': text})['job']
        for last in events:
            heard += [last['message']['id']] if 'message' in last else []
            mine |= last.get('turn') == job
            if not mine:                                                # the end of a turn this one waits for
                continue
            if last.get('done') == job:
                after = next(events)                                    # the session as the job leaves it
                break
            logged = last.get('logged', logged)
            if 'text' in last:
                pieces.append(last['text'])
                times.append(time.monotonic())
            if 'result' in last:
                seen['events'].append(last)
            if 'retry' in last:
                seen['retries'].append(last['retry'])
            if 'running' in last:
                seen['running'].append(last['running'])
            if 'spent' in last:
                seen['costs'][name] = last['spent']
            if 'prompt' in last:
                seen['prompts'][name] = last['prompt']
            if 'fold' in last:                                              # before the reply to come: the log's next message
                seen['folds'].setdefault(name, {})[logged] = last['fold']
            if 'calling' in last:
                calls.append([last['calling'], ''])
            if 'input' in last:
                calls[-1][1] += last['input']
            seen['forming'] |= last.get('forming', False)
            if 'memory' in last:
                seen.setdefault('memories heard', {}).setdefault(name, []).append(last['memory'])
                remembered.append(last['memory'])
            end = last if 'end' in last else end
            if 'approve' in last:                                           # a call of the reply just logged, or a subagent's, which the log doesn't have
                asked = last['approve']
                if not asked.get('agent'):
                    reply = call(port, f'/api/s/{name}/messages?from={logged - 1}')[0]
                    if not any(b.get('id') == asked['id'] and b['name'] == asked['tool'] for b in reply['content']):
                        raise SystemExit(f'{name}: asked about {asked}, which the reply just logged doesn\'t have: {reply}')
                seen['asked'].append(asked['tool'])
                seen.setdefault('approvals', []).append(asked)
                if (status := call(port, '/api/status', {}).get(name)) != 'asking':             # the sidebar shows it waiting for the user
                    raise SystemExit(f'{name}: waits for an answer about {asked["tool"]}, and its status is {status}')
                choice = (answers or {}).get(asked['tool'], 'allow')   # an answer, or for questions what the user gives: {answers, annotations}
                call(port, f'/api/s/{name}/approve', {'id': asked['id'], 'answer': 'answer', **choice} if isinstance(choice, dict) else {'id': asked['id'], 'answer': choice})
            thoughts.append(last.get('thinking', ''))
    seen['calls'] = calls
    for _ in range(50):   # done, its memories formed: settled once its thread says it's idle, just after
        status = call(port, '/api/status', {}).get(name)
        if status in ((None, 'unseen') if end.get('end') is None else ('failed',)): break   # a turn that failed shows so
        time.sleep(0.05)
    else:
        raise SystemExit(f'{name}: its turn is done, and its status is still {status}')
    if status is not None:   # green or red until the user looks at it, and then as it is
        seen['statuses'].append(status)
        if (looked := call(port, '/api/status', {'viewing': name}).get(name)) in ('unseen', 'failed'):   # looking clears them; a companion may be at work again
            raise SystemExit(f'{name}: {status} until it was looked at, and after, {looked}')
    if (ks := [m['k'] for m in remembered if m['stage'] == 'prefill']) and (ks[0] != 1 or ks != sorted(ks)):   # the job's memories, counted from its first
        raise SystemExit(f'{name}: a job\'s memories were numbered {ks}')
    if end.get('end', 'never ended') is not None:
        raise SystemExit(f'{name}: "{(text or "(continue)")[:40]}" got {end or last}')
    # the session is read after the messages the page has, so a message that joins in between comes
    # after it (api::follow): the first heard may be below start
    first = heard[0] if heard else start
    if start is not None and (heard != list(range(first, first + len(heard))) or first > start) or 'state' not in after \
            or not after['state']['running'] and first + len(heard) != after['state']['messages']:
        raise SystemExit(f'{name}: a page following the session heard the messages {heard} after {start}, then {str(after)[:80]}')   # each once, as they joined the log
    return ''.join(pieces), ''.join(thoughts), times


STAGES = ['prefill', 'thinking', 'generating']
CONTEXT_SAYS = 'Current context (it replaces any earlier one):'   # how a context message starts (context.rs)
CHANGES_SAY = "What's changed in your context since the last context message"   # how one that says only what changed starts


def misreported(heard, layers):
    """Why the progress of memories forming that a page heard (Memory in work.rs) is wrong, if it is:
    each request, from its prefill (its prompt estimated, no tokens yet), goes on through its reasoning
    to its text, never back, its tokens growing within a stage; it's the kth of those due; it forms an
    L1 or a merge of 2 memories or more; and once its text came, that memory is in its layer (`layers`,
    the session's records by layer)."""
    requests = [[m] if m['stage'] == 'prefill' else [] for m in heard[:1]]
    for m in heard[1:]:
        if m['stage'] == 'prefill':
            requests.append([m])
        else:
            requests[-1].append(m)
    for request in requests:
        first, key = request[0], lambda m: (m['k'], m['of'], m['level'], m['first'], m['last'], m['merges'], m['prompt'])
        steps = [(STAGES.index(m['stage']), m['tokens']) for m in request]
        if first['stage'] != 'prefill' or first['tokens'] != 0 or first['prompt'] <= 0 or any(key(m) != key(first) for m in request) or steps != sorted(steps) \
                or any(t <= 0 for stage, t in steps[1:]) or not 1 <= first['k'] <= first['of'] or (first['level'] == 1) != (first['merges'] == 0) or first['merges'] == 1 \
                or not first['first'] <= first['last'] or any(not 0 <= m['elapsed'] < 60 for m in request):
            return f'a memory\'s request went {request}'
        if steps[-1][0] == 2 and not any((m['first'], m['last']) == (first['first'], first['last']) for m in layers[first['level']]):
            return f'a memory of messages {first["first"]}–{first["last"]} that the page heard written isn\'t in layer {first["level"]}'
    return None


def settle(port, name):
    """The session's state once its job (a turn, then its memories forming) is done, in seconds."""
    for _ in range(400):
        if not (state := call(port, f'/api/s/{name}'))['running']:
            return state
        time.sleep(0.05)
    raise SystemExit(f'{name}: a job still runs after 20 s')


def peak_kb(pid, of='VmHWM') -> int:
    return int(next(line.split()[1] for line in open(f'/proc/{pid}/status') if line.startswith(of)))


def peak_from_now(pid) -> int:
    """The process's size now, from which its peak counts again (Linux resets it on clear_refs 5)."""
    Path(f'/proc/{pid}/clear_refs').write_text('5')
    return peak_kb(pid, 'VmRSS')


def chat(port, name, turns, start, window=WINDOW):
    for t in range(start, start + turns):
        text = f'Message {t}: ' + ' '.join(f'word{t % 7}' for _ in range(150))
        reply, thinking, _ = say(port, name, text)
        state = settle(port, name)
        logged = call(port, f'/api/s/{name}/messages?from={state["messages"] - 1}')[0]
        # what streamed is the logged reply's start: a page a moment behind when it's logged reads the rest from the log;
        # the page gets the reasoning without its signature
        if not words(logged).startswith('Reply ') or not words(logged).startswith(reply) or not words(logged, 'thinking').startswith(thinking) \
                or any('signature' in b for b in logged['content']):
            raise SystemExit(f'turn {t}: the page got {reply[:60]!r} after {thinking[:40]!r}, the log holds {logged}')
        seen['thought'] += bool(thinking)
        if state['armed'] and state['armed'] > window * 1.02:
            raise SystemExit(f'turn {t}: a context of {state["armed"]} tokens in a window of {window}')
        if state['prompt'] != seen['prompts'][name]:                         # the last reply's, though memories' requests come after it
            raise SystemExit(f'turn {t}: the last prompt {state["prompt"]}, the last reply\'s {seen["prompts"][name]}')
    return state


def misgrouped(state, layers) -> str | None:
    """Why a session's merges aren't as memory formation makes them, if they aren't: each the fewest
    memories, at least min_merge_memories (or two, when folding needs them), that hold a chunk's tokens, of the layer below, or, lifted, of runs of
    several layers below, the highest first, side by side; each layer's merged memories its oldest,
    each merged once; each memory covering the chunks its members do."""
    target, covers, taken = state['settings']['config']['target_chunk_tokens'], state['covers'], set()
    least = state['settings']['config']['min_merge_memories']
    chunks = lambda level, j: (j, j + 1) if level == 1 else tuple(covers[level - 2][j])
    for n in range(2, len(layers)):
        for p, m in enumerate(layers[n]):
            runs = m['merges'] if isinstance(m['merges'][0], list) else [[n - 1, *m['merges']]]
            members = [(level, j) for level, a, b in runs for j in range(a, b + 1)]
            tokens, spans = [layers[level][j]['tokens'] for level, j in members], [chunks(*node) for node in members]
            if runs[0][0] != n - 1 or [r[0] for r in runs] != sorted({r[0] for r in runs}, reverse=True) or len(members) < 2 or sum(tokens) < target \
                    or len(members) > least and sum(tokens[:-1]) >= target or any(a[1] != b[0] for a, b in zip(spans, spans[1:])) or tuple(covers[n - 2][p]) != (spans[0][0], spans[-1][1]) or taken & set(members):
                return f'L{n} {p} merged {runs}, memories of {tokens} tokens (a chunk {target}) covering {spans}, as L{n} covers {covers[n - 2][p]}'
            taken |= set(members)
    for level in range(1, len(layers)):
        if (merged := sorted(j for k, j in taken if k == level)) != list(range(len(merged))):
            return f'L{level}\'s merged memories {merged[:12]} are not its oldest'
    return None


def lifted(tls, ca) -> str:
    """A session whose memories are large beside its chunks, so they merge two at a time, a layer
    forms every few turns and each keeps a memory no merge has taken: in a window too small for those
    and the tail, the oldest of them merge across layers (lifted), and every turn still gets its
    reply. A session with a head (config.head_window_tokens) starts every request with it, a reply's
    or a memory's, once it has folded too, and can't change it once a chunk has closed."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--no-bash')
    try:
        configure(root, f'https://localhost:{mock_port}', LIFTED, 400, 200)
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['presets']['default']['questions'] = False   # its windows are too small for ask_user's definition
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'lifted'})
        state = chat(port, 'lifted', 60, 0, LIFTED)
        layers = [call(port, f'/api/s/lifted/layer/{n}?from=0') for n in range(len(state['layers']))]
        lifts = [(n, m['merges']) for n in range(2, len(layers)) for m in layers[n] if isinstance(m['merges'][0], list)]
        if (why := misgrouped(state, layers)) or not lifts:
            raise SystemExit(why or f'no memories lifted in a window of {LIFTED}: layers {state["layers"]}, frontier {state["frontier"]}')
        call(port, '/api/sessions', {'name': 'backlog'})                 # memories down while a session grows in a roomy window,
        call(port, '/api/s/backlog/settings', {'window': 20000})         # then back as the window shrinks: the next turn waits
        seen['forgetful'] = True                                         # for every memory it takes to fit
        chat(port, 'backlog', 12, 0, 20000)
        seen['forgetful'], before = False, call(port, '/api/s/backlog')['layers']
        call(port, '/api/s/backlog/settings', {'window': LIFTED})
        after = chat(port, 'backlog', 1, 12, LIFTED)['layers']
        if sum(before[1:]) or sum(after[1:]) <= 3:
            raise SystemExit(f'a turn that waited for its memories found layers {before} and left {after}')
        call(port, '/api/sessions', {'name': 'pondering'})               # a summarizer whose tokens run out while it thinks: the turn
        call(port, '/api/s/pondering/settings', {'window': LIFTED})     # that waits for its memories says why they don't form
        seen['long-winded'] = True
        try:
            for t in range(40):
                say(port, 'pondering', f'Message {t}: ' + ' '.join(f'word{t % 7}' for _ in range(150)))
                settle(port, 'pondering')
            raise SystemExit('a session whose memories never formed fit its window for 40 turns')
        except SystemExit as stopped:
            if "The context doesn't fit" not in str(stopped) or 'A memory it waits for doesn\'t form: the summarizer\'s reply ran out of its' not in str(stopped):
                raise
        seen['long-winded'] = False
        call(port, '/api/sessions', {'name': 'headed'})                  # its oldest messages kept raw (the head): every request, a reply's
        call(port, '/api/s/headed/settings', {'window': 5500, 'fold_above': 4500, 'fold_to': 3900, 'config': {'head_window_tokens': 250}})   # or a memory's, starts with them
        opening = 'You are Wren, a quiet lighthouse keeper who answers in short sentences. ' + ' '.join(['tide'] * 30)
        say(port, 'headed', opening)
        for t in range(30):
            say(port, 'headed', f'wren-{t}: ' + ' '.join(f'word{t % 7}' for _ in range(80)))
            settle(port, 'headed')
        heads = seen['heads']
        if not any(memory for memory, _, _ in heads) or not any(folded for memory, _, folded in heads if not memory) or any(not first.startswith(opening) for _, first, _ in heads):   # its first message, which what comes after it from the user's side joins
            raise SystemExit(f'a session with a head made {len(heads)} requests ({sum(m for m, _, _ in heads)} for memories, {sum(f for m, _, f in heads if not m)} folded), starting with {sorted({first[:30] for _, first, _ in heads})}')
        try:
            call(port, '/api/s/headed/settings', {'config': {'head_window_tokens': 500}})
            raise SystemExit('the head changed after a chunk had closed')
        except urllib.error.HTTPError as error:
            if error.code != 400 or 'head_window_tokens stays' not in json.loads(error.read())['error']:
                raise SystemExit(f'a new head after a chunk had closed got {error.code}')
        call(port, '/api/sessions', {'name': 'banded'})                  # a band in a big window: past fold_above it folds, down to fold_to (or under it)
        for wrong in ({'fold_above': 19500}, {'fold_above': 4000, 'fold_to': 4500}, {'fold_above': None}, {'fold_to': None}, {'config': {'target_chunk_tokens': 0}}):   # never blank
            try:
                call(port, '/api/s/banded/settings', {'window': 20000, **wrong})
                raise SystemExit(f'the settings took {wrong} in a window of 20000, 1000 of it the reply\'s')
            except urllib.error.HTTPError as error:
                if error.code != 400 or not re.search('fold_|a chunk', json.loads(error.read())['error']):
                    raise SystemExit(f'{wrong} got {error.code}')
        band, asked = {'window': 20000, 'fold_above': 5500 + JOBS, 'fold_to': 3500 + JOBS, 'config': {'compression_max_tokens': 24000}}, len(seen['memory max'])   # memories of up to 24000 tokens, past the library's 16000
        overhead, contexts = call(port, '/api/s/banded/settings', band)['overhead'], []   # the tools and system prompt
        for t in range(40):
            contexts.append(chat(port, 'banded', 1, t, 20000)['armed'])
        folds = [i for i in range(1, len(contexts)) if contexts[i] < contexts[i - 1]]
        if max(contexts) > band['fold_above'] - overhead or not folds or any(contexts[i] > band['fold_to'] - overhead for i in folds) or len(folds) > len(contexts) // 4:
            raise SystemExit(f'contexts in a band of {band["fold_to"]} to {band["fold_above"]} tokens of prompt: {contexts}, folding at {folds}')
        layers = [call(port, f'/api/s/banded/layer/{n}?from=0') for n in range(len(call(port, '/api/s/banded')['layers']))]
        within = lambda b, a: layers[a[0]][a[1]]['first'] <= layers[b[0]][b[1]]['first'] and layers[b[0]][b[1]]['last'] <= layers[a[0]][a[1]]['last']
        unfolding = [f for f in seen['folds']['banded'].values() if any(b[0] < a[0] and within(b, a) for a in f['from'] for b in f['into'])]
        if unfolding:                                                    # a fold that went under fold_to stays there, unfolding nothing back
            raise SystemExit(f'a fold unfolded a memory back: {unfolding[0]}')
        call(port, '/api/s/banded/settings', {'fold_above': 16000, 'fold_to': 14000})   # room to spare: it never unfolds into it
        grown = chat(port, 'banded', 1, 40, 20000)['armed'] - contexts[-1]
        if not 0 < grown < 1000 or seen['folds'].get('banded', {}).get(call(port, '/api/s/banded')['messages'] - 1):
            raise SystemExit(f'given room to spare, a context of {contexts[-1]} tokens grew by {grown} in a turn, folding as {seen["folds"].get("banded")}')
        if set(seen['memory max'][:asked]) != {20000} or set(seen['memory max'][asked:]) != {24000}:   # a first run's 20000, then the session's own
            raise SystemExit(f'memory requests asked for {seen["memory max"][:asked][:4]}, then {seen["memory max"][asked:][:4]} tokens')
        return f'{len(lifts)} lifted merges (the first L{lifts[0][0]} of {lifts[0][1]}), layers {state["layers"]}, frontier {state["frontier"]}; ' \
               f'a turn waited for {sum(after[1:])} memories; contexts in a band of {band["fold_to"]} to {band["fold_above"]} folded {len(folds)} times in 40 turns, and given room grew by {grown} in a turn, unfolding none'
    finally:
        app.terminate()
        mock.shutdown()


def streamed_large(tls, ca) -> str:
    """A session of large messages in a huge window, each context streaming all of them: from the
    second turn to the last the contexts grow sixfold, and the app's peak memory may grow by less
    than three messages, and no more as the page lists them all; a message pasted past a megabyte joins
    the log whole, and a body that isn't JSON is refused. The app runs without bash (--no-bash), which a
    session with a workspace then lacks."""
    port, root, size, mock_port = free_port(), tempfile.mkdtemp(), 900_000, free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--no-bash')
    try:
        configure(root, f'https://localhost:{mock_port}', 20000000, 30000, 3000)
        call(port, '/api/sessions', {'name': 'large', 'workspace': tempfile.mkdtemp()})
        r, _ = following(port, 'large')                                  # an idle page hears a blank line every few seconds
        with r:
            waited = (r.readline(), time.monotonic())[1]
            if r.readline() != b'\n' or time.monotonic() - waited > 6:
                raise SystemExit('a page following a session no turn runs in heard no heartbeat')
        if (tools := call(port, '/api/s/large')['tools']) != ['edit']:
            raise SystemExit(f'without bash, a session with a workspace has tools {tools}, not only edit')
        peaks, contexts = [], []
        for t in range(12):
            words = ' '.join(f'w{t}x{i}' for i in range(size // 8))[:size]
            say(port, 'large', words)
            settle(port, 'large')
            peaks.append(peak_kb(app.pid))
            contexts.append(seen['largest'] // 1024)
        if peaks[-1] - peaks[1] > 3 * size // 1024:
            raise SystemExit(f'peak memory grew from {peaks[1]} KB to {peaks[-1]} KB as contexts grew from {contexts[1]} KB to {contexts[-1]} KB')
        before = peak_from_now(app.pid)                                  # the listing's own peak, however high the turns' went
        if len([m for m in call(port, '/api/s/large/messages') if m['participant'] != 'context']) != 24 or (listed := peak_kb(app.pid)) - before > 3 * size // 1024:
            raise SystemExit(f'listing the messages took the app from {before} KB to a peak of {listed} KB')
        say(port, 'large', 'p' * 1_500_000)                              # a paste past a megabyte
        if len([m for m in call(port, '/api/s/large/messages?from=24') if m['participant'] == 'user'][0]['content'][0]['text']) != 1_500_000:
            raise SystemExit('a pasted message past a megabyte did not join the log whole')
        try:
            urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/api/s/large/say', data=b'{not JSON', headers={'x-connectome': '1'}), timeout=10)
            raise SystemExit('the app took a body that is not JSON')
        except urllib.error.HTTPError as error:
            if error.code != 400 or 'body' not in json.loads(error.read())['error']:
                raise SystemExit(f'a body that is not JSON got {error.code}')
        return f'contexts of {contexts[1]} KB to {contexts[-1]} KB streamed at peaks of {peaks[1]} KB to {peaks[-1]} KB'
    finally:
        app.terminate()
        mock.shutdown()


def tooled(tls, ca, baseline) -> str:
    """A session whose model calls bash in its workspace and the tools of two MCP servers (fake_mcp.py,
    the second, whose tools are wordy, shadowing the first's add), and of none; a session without a
    workspace has no bash. Each call runs once the user allows it, or always allows its tool for the
    session, and fails if they deny it, the tools always allowed kept across a restart; a command past
    its timeout is killed with the processes it started, and it or an MCP call past its timeout fails
    without holding up the next call; a server that stops starts again. In the sandbox, bash sees its
    workspace, read-write, and the paths settings.json names, as an edit by hand leaves them, and a
    timeout still kills all it started. A page that comes in while a turn waits for an answer gets
    the turn so far, then the rest as it happens, the same as the page that started it, and answers;
    a page following no turn gets nothing. Every call gets its result,
    in the log and on the page; the requests fit the window with the tool definitions counted, which
    leave the price multiplier near a session's without them (from `baseline`); a turn that never stops
    calling tools runs on past 64 steps until the user stops it, memories forming between its steps;
    and memories of the calls form with the tools declared but not callable. With the session's
    images on, read_image gives back a PNG, JPEG or GIF in the workspace as an image, and refuses other
    files, ones past what the API takes and ones out of the workspace; off, it isn't declared. ask_user's questions wait
    for the user's answers, which are their result, or their decline, never the allow list; with the
    session's questions off, it isn't declared."""
    port, root, work, fake, window, mock_port = free_port(), tempfile.mkdtemp(), tempfile.mkdtemp(), str(HERE / 'fake_mcp.py'), 13500, free_port()   # every tool declared (context.rs)
    mock = serve(mock_port, tls)
    servers = {'first': {'command': sys.executable, 'args': [fake]}, 'second': {'command': sys.executable, 'args': [fake, '--shadow', '--wordy']},
               'broken': {'command': '/nonexistent/server'}}
    Path(root, 'mcp.json').write_text(json.dumps({'mcpServers': servers}))

    def start():
        return launch(root, port, ca, '--tool-timeout', '1')
    app, seen['limit'] = start(), window
    configure(root, f'https://localhost:{mock_port}', window, 2381, 595.25)
    everything = json.loads(Path(root, 'settings.json').read_text())
    everything['presets']['default']['questions'] = False   # its window's budget is set without ask_user's definition; questions go on where they're tried
    Path(root, 'settings.json').write_text(json.dumps(everything))

    def results(text, answers=None, asked=None):
        """The results the turn's tool calls got, by the call's place in the reply."""
        before = len(seen['asked'])
        say(port, 'tools', text, answers)
        settle(port, 'tools')
        if asked is not None and seen['asked'][before:] != asked:
            raise SystemExit(f'"{text}" asked to run {seen["asked"][before:]}, not {asked}')
        return {r['tool_use_id'].split('-')[1]: r for r in seen['results'][-1]}
    try:
        call(port, '/api/sessions', {'name': 'tools', 'workspace': work + '/'})   # kept without the slash
        if (names := call(port, '/api/sessions', {'name': 'bare'})['tools']) != ['fail', 'picture', 'hang', 'die', 'add']:
            raise SystemExit(f'a session without a workspace has tools {names}')
        if call(port, '/api/s/bare')['spent'] is not None or call(port, '/api/s/bare')['prompt'] is not None:
            raise SystemExit('a session no request has priced has a cost')
        if (spaces := {s['name']: s['workspace'] for s in call(port, '/api/sessions')}) != {'tools': work, 'bare': None}:
            raise SystemExit(f'the sessions\' workspaces: {spaces}')
        state = call(port, '/api/s/tools')
        if (names := state['tools']) != ['bash', 'edit', 'fail', 'picture', 'hang', 'die', 'add'] or state['overhead'] < 2000:
            raise SystemExit(f'tools {names} ({state["overhead"]} tokens): expected bash, edit, the first server\'s but its add, then the second\'s wordy add')
        ran = len(seen['running'])
        got = results('please use tools now', {'fail': 'deny', 'picture': 'always'}, ['add', 'fail', 'picture'])
        if [(r['tool'], r['id'].split('-')[1]) for r in seen['running'][ran:]] != [('add', '0'), ('picture', '2'), ('nope', '3')]:   # the denied one never runs
            raise SystemExit(f'the page heard calls running: {seen["running"][ran:]}')
        expected = {'0': [{'type': 'text', 'text': '5 (shadow)'}], '1': "the user didn't allow this call",
                    '2': [{'type': 'text', 'text': 'a picture:'}, {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'iVBORw0KGgo='}}],
                    '3': 'no tool nope'}
        if {k: r['content'] for k, r in got.items()} != expected or [k for k, r in sorted(got.items()) if r.get('is_error')] != ['1', '3']:
            raise SystemExit(f'tool results: {got}')
        if [e['result']['toolUseId'][-1] for e in seen['events']] != ['0', '1', '2', '3'] or 'iVBORw0KGgo' in json.dumps(seen['events']):
            raise SystemExit(f'the page got {seen["events"]}')
        call(port, '/api/sessions', {'name': 'asker'})                   # its own session, so the tools session's budget stays as it was
        call(port, '/api/s/asker/settings', {'questions': True})
        colors, pets = 'What is your favorite color?', 'Which pets do you like?'
        questions = {'questions': [{'question': colors, 'header': 'Color', 'options': [{'label': 'Red', 'description': 'Warm'}, {'label': 'Blue', 'description': 'Cool'}]},
                                   {'question': pets, 'header': 'Pets', 'options': [{'label': 'Cats', 'description': 'Cats'}, {'label': 'Dogs', 'description': 'Dogs'}], 'multiSelect': True}]}
        given = {'answers': {colors: 'Blue', pets: 'Cats, Dogs'}, 'annotations': {colors: {'notes': 'navy if possible'}}}
        asking = 'call ' + json.dumps([['ask_user', questions]])
        before = len(seen['asked'])
        say(port, 'asker', asking, {'ask_user': given})
        got = seen['results'][-1][0]
        if got.get('content') != f'The user answered: "{colors}"="Blue" notes: navy if possible, "{pets}"="Cats, Dogs".' or got.get('is_error') \
                or seen['approvals'][-1]['input'] != questions or seen['asked'][before:] != ['ask_user']:
            raise SystemExit(f'ask_user, answered, gave {got}, asked as {seen["approvals"][-1]}')
        say(port, 'asker', asking, {'ask_user': 'deny'})
        got = seen['results'][-1][0]
        if (got.get('content'), got.get('is_error')) != ('The user declined to answer the questions.', True) or 'ask_user' in call(port, '/api/s/asker')['tools']:
            raise SystemExit(f'ask_user, declined, gave {got}; the tools listed to always allow are {call(port, "/api/s/asker")["tools"]}')
        call(port, '/api/s/asker/settings', {'questions': False})   # still declared, as every tool is (context.rs): a call fails, saying why
        asked = len(seen['asked'])
        say(port, 'asker', asking)
        got, said = seen['results'][-1][0], [words(m) for m in call(port, '/api/s/asker/messages') if m['participant'] == 'context'][-1]
        if (got.get('content'), got.get('is_error')) != ('the user has turned questions off', True) or len(seen['asked']) != asked or 'ask_user' not in seen['requests'][-1][1] \
                or 'ask_user (the user has turned questions off)' not in said:
            raise SystemExit(f'with questions off, ask_user gave {got}, the context message says {said!r}')
        if b'iVBORw0KGgo=' in Path(root, 'tools', 'messages.jsonl').read_bytes():
            raise SystemExit('an MCP image was copied into the log')
        allowed = json.loads(Path(root, 'tools', 'session_settings.json').read_text())['allow']
        if allowed != ['picture'] or call(port, '/api/s/tools')['settings']['allow'] != ['picture'] or call(port, '/api/s/bare')['settings']['allow']:
            raise SystemExit(f'always allowed: {allowed}, in the session only')
        blocks = [b for m in call(port, '/api/s/tools/messages') for b in m['content']]          # the page gets an image's size, not its data
        if not any(b['type'] == 'tool_use' and (b['name'], b['input']) == ('add', {'a': 2, 'b': 3}) for b in blocks) or 'iVBORw0KGgo' in json.dumps(blocks) \
                or not any(b['type'] == 'tool_result' and b.get('isError') and b['content'] == "the user didn't allow this call" for b in blocks) \
                or {'type': 'image', 'kb': 0} not in [c for b in blocks if b['type'] == 'tool_result' and isinstance(b['content'], list) for c in b['content']]:
            raise SystemExit(f'the log shows {json.dumps(blocks)[:400]}')
        got = results('call [["bash", {"command": "pwd; echo out; echo err >&2; exit 3"}]]', {'bash': 'always'}, ['bash'])
        if got['0']['content'] != f'{work}\nout\nerr\n\n[exit code 3]' or got['0'].get('is_error'):
            raise SystemExit(f'bash: {got}')
        started = time.monotonic()
        got = results('call [["bash", {"command": "(sleep 0.8; touch survived) & sleep 5; echo never", "timeout": 0.4}]]', asked=[])
        if got['0']['content'] != '\n[killed after 0.4 s]' or not got['0'].get('is_error') or time.monotonic() - started > 4:
            raise SystemExit(f'bash past its timeout: {got} after {time.monotonic() - started:.1f} s')
        time.sleep(max(0.0, started + 1.4 - time.monotonic()))
        if Path(work, 'survived').exists():
            raise SystemExit('a process that a command past its timeout started outlived it')
        shared, shown, secret = Path(root, 'shared'), Path(root, 'shown'), Path(root, 'secret')
        shared.mkdir()
        shown.mkdir()
        Path(shown, 'seen').write_text('seen\n')
        secret.write_text('hidden')
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['sandbox'].update(ro=everything['sandbox']['ro'] + [str(shown)], rw=[str(shared)], network=False)   # the rest of /tmp, where root is, out of sight
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/s/tools/settings', {'sandbox': True})
        command = f'pwd; echo made > inside; cat inside; echo noted > {shared}/note; cat {secret} 2>&1; cat {shown}/seen; touch {shown}/x 2>&1; touch /stray 2>&1; echo $$; tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d " "'
        got = results('call ' + json.dumps([['bash', {'command': command}]]), asked=[])
        sandboxed = f"{work}\nmade\ncat: {secret}: No such file or directory\nseen\ntouch: cannot touch '{shown}/x': Read-only file system\ntouch: cannot touch '/stray': Read-only file system\n2\nlo\n\n[exit code 0]"
        if got['0']['content'] != sandboxed or Path(work, 'inside').read_text() != 'made\n' or Path(shared, 'note').read_text() != 'noted\n':
            raise SystemExit(f'bash in the sandbox: {got}')
        started = time.monotonic()
        got = results('call ' + json.dumps([['bash', {'command': '(sleep 0.8; touch survived) & sleep 5', 'timeout': 0.4}]]), asked=[])
        time.sleep(max(0.0, started + 1.4 - time.monotonic()))
        if got['0']['content'] != '\n[killed after 0.4 s]' or Path(work, 'survived').exists():
            raise SystemExit(f'a sandboxed command past its timeout: {got}, or what it started outlived it')
        os.symlink(root, Path(work, 'out'))                             # edits, in the sandbox and out of it: a file made, its text replaced; refusals; ways out
        for sandboxed in (True, False):
            call(port, '/api/s/tools/settings', {'sandbox': sandboxed})
            shutil.rmtree(Path(work, 'notes'), ignore_errors=True)
            edits = [{'path': 'notes/a.txt', 'old': '', 'new': 'one\ntwo\ntwo\n'}, {'path': 'notes/a.txt', 'old': 'one', 'new': 'uno'},
                     {'path': 'notes/a.txt', 'old': 'two', 'new': 'dos'}, {'path': 'notes/a.txt', 'old': 'two', 'new': 'dos', 'all': True},
                     {'path': 'notes/a.txt', 'old': 'three', 'new': 'x'}, {'path': 'notes/a.txt', 'old': '', 'new': 'x'},
                     {'path': '../escaped', 'old': '', 'new': 'x'}, {'path': 'new/../../escaped', 'old': '', 'new': 'x'}, {'path': f'{root}/escaped', 'old': '', 'new': 'x'},
                     {'path': 'out/escaped', 'old': '', 'new': 'x'}]
            got = results('call ' + json.dumps([['edit', e] for e in edits]), asked=['edit'] * len(edits))
            outcomes = [(got[str(k)]['content'], got[str(k)].get('is_error', False)) for k in range(len(edits))]
            outside = lambda path: (f'{path} is outside the workspace, {work}', True)
            expected = [('made notes/a.txt, 3 lines', False), ('edited notes/a.txt at line 1', False),
                        ('the text to replace is in notes/a.txt 2 times: give more of it, around the change, or all', True), ('edited notes/a.txt in 2 places, the first at line 2', False),
                        ("the text to replace isn't in notes/a.txt", True), ('notes/a.txt exists: give the text to replace in it', True), outside('../escaped'), outside('new/../../escaped'), outside(f'{root}/escaped'), outside('out/escaped')]
            if outcomes != expected or Path(work, 'notes/a.txt').read_text() != 'uno\ndos\ndos\n' or Path(root, 'escaped').exists() or Path(work).parent.joinpath('escaped').exists():
                raise SystemExit(f'edits{" in the sandbox" if sandboxed else ""}: {outcomes}')
            if [[tool, json.loads(given)] for tool, given in seen['calls']] != [['edit', e] for e in edits]:
                raise SystemExit(f'the calls as the reply streamed them: {seen["calls"][:2]}')
        os.remove(Path(work, 'out'))
        call(port, '/api/sessions', {'name': 'reading', 'workspace': work})   # in the sandbox, a command reads the file, which says so when there's none
        call(port, '/api/s/reading/settings', {'allow': ['edit']})
        for sandboxed in (True, False):
            call(port, '/api/s/reading/settings', {'sandbox': sandboxed})
            say(port, 'reading', 'call ' + json.dumps([['edit', {'path': 'notes/none.txt', 'old': 'x', 'new': 'y'}]]))
            missing = [b for m in call(port, '/api/s/reading/messages') for b in m['content'] if b['type'] == 'tool_result'][-1]['content']
            if missing != (f'notes/none.txt: cat: {work}/notes/none.txt: No such file or directory' if sandboxed else 'notes/none.txt: No such file or directory (os error 2)'):
                raise SystemExit(f'an edit of a file there isn\'t{", in the sandbox," if sandboxed else ""} said {missing!r}')
            say(port, 'reading', 'echo next')                           # the mock answers results and a message together with a reply
        call(port, '/api/sessions', {'name': 'seeing', 'workspace': work})   # read_image, for a model that takes images: images, and refusals of the rest
        call(port, '/api/s/seeing/settings', {'images': True, 'allow': ['read_image']})
        pictures = {'pictures/dot.png': b'\x89PNG\r\n\x1a\nfake', 'pictures/dot.jpg': b'\xff\xd8\xff\xe0fake', 'pictures/big.gif': b'GIF89a' + bytes(5 * 1024 * 1024 // 4 * 3 - 5)}
        for path, data in pictures.items():
            Path(work, path).parent.mkdir(exist_ok=True)
            Path(work, path).write_bytes(data)
        reads = ['pictures/dot.png', 'pictures/dot.jpg', 'notes/a.txt', 'pictures/big.gif', '../x.png']
        shown = lambda path, kind: ([{'type': 'text', 'text': path}, {'type': 'image', 'source': {'type': 'base64', 'media_type': f'image/{kind}', 'data': base64.b64encode(pictures[path]).decode()}}], False)
        expected = [shown('pictures/dot.png', 'png'), shown('pictures/dot.jpg', 'jpeg'), ("notes/a.txt isn't a PNG, JPEG or GIF; convert it to one first", True),
                    ('pictures/big.gif is 3.8 MB, past the 3.75 MB an image may be; make it smaller first', True), (f'../x.png is outside the workspace, {work}', True)]
        for sandboxed in (True, False):
            call(port, '/api/s/seeing/settings', {'sandbox': sandboxed})
            say(port, 'seeing', 'call ' + json.dumps([['read_image', {'path': p}] for p in reads]))
            got = {r['tool_use_id'].split('-')[1]: r for r in seen['results'][-1]}
            outcomes = [(got[str(k)]['content'], got[str(k)].get('is_error', False)) for k in range(len(reads))]
            if outcomes != expected or call(port, '/api/s/seeing')['tools'][:3] != ['bash', 'edit', 'read_image']:
                raise SystemExit(f'read_image{" in the sandbox" if sandboxed else ""}: {str(outcomes)[:600]}; the tools {call(port, "/api/s/seeing")["tools"]}')
        call(port, '/api/s/seeing/settings', {'images': False})          # still declared, as every tool is (context.rs): a call fails, saying why
        say(port, 'seeing', 'call ' + json.dumps([['read_image', {'path': reads[0]}]]))
        got = seen['results'][-1][0]
        if (got.get('content'), got.get('is_error')) != ('the user has turned images off', True) or 'read_image' not in seen['requests'][-1][1] \
                or 'read_image' in call(port, '/api/s/seeing')['tools'] or 'read_image' in call(port, '/api/s/tools')['tools']:
            raise SystemExit(f'with images off read_image gave {got}; the tools that ask: {call(port, "/api/s/seeing")["tools"]}, and the tools session\'s, never on, {call(port, "/api/s/tools")["tools"]}')
        got = results('call [["hang", {}], ["picture", {}]]', asked=['hang'])
        if got['0']['content'] != 'MCP server first: tools/call timed out after 1 s' or got['1'].get('is_error'):
            raise SystemExit(f'a call past its timeout, then another of the same server: {got}')
        got = results('call [["die", {}], ["picture", {}]]', asked=['die'])
        if got['0']['content'] != 'MCP server first: the server stopped' or got['1'].get('is_error'):
            raise SystemExit(f'a server that stops, then a call that starts it again: {got}')
        first, job, asking, state = [], [], 'call ' + json.dumps([['add', {'a': 1, 'b': 2}]]), call(port, '/api/s/tools')

        def started():                                                  # a page that sends a message, following the session until its turn is done
            r, events = following(port, 'tools', timeout=60)
            with r:
                first.append(next(events))
                job.append(call(port, '/api/s/tools/say', {'text': asking})['job'])
                for e in events:
                    first.append(e)
                    if e.get('done') == job[0]:
                        break
        starter = threading.Thread(target=started)
        starter.start()
        for _ in range(500):                                            # until the turn waits for an answer, which it does until one comes
            if any('approve' in e for e in first) and call(port, '/api/s/tools')['running']:
                break
            time.sleep(0.02)
        else:
            raise SystemExit('a turn waiting for an answer did not show as running')
        try:
            call(port, '/api/s/tools/approve', {'id': 'call-none', 'answer': 'allow'})
            raise SystemExit('a turn waiting for an answer took one for a call that is not waiting')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        late = []
        time.sleep(1.5)                                                  # the call waits however long the answer takes
        r, events = following(port, 'tools')
        with r:
            for e in events:
                late.append(e)
                if 'approve' in e:
                    call(port, '/api/s/tools/approve', {'id': e['approve']['id'], 'answer': 'allow'})
                if e.get('done') == job[0]:
                    break
        starter.join()
        queued = 'Message after the turn'
        say(port, 'tools', queued)
        # it hears the session (the turn running), then the turn's start and where
        # the log stands (the message and the reply that calls logged, none of the reply's pieces), then what the first
        # page hears from there on, but the messages, which each page reads from the log from where it started, and the
        # queue, which a page hears in the session as it comes in and then as it changes
        outline = lambda events: [e for e in events if not {'text', 'thinking', 'message', 'state', 'queue', 'memory'} & set(e)]   # of a memory's progress, a page that comes in hears the newest
        kinds = [next(iter(e)) for e in outline(late) if not {'logged', 'forming', 'spent', 'prompt'} & set(e)]
        if outline(first)[-len(outline(late)) + 1:] != outline(late)[1:] or not late[0]['state']['running'] \
                or outline(late)[:2] != [{'turn': job[0]}, {'logged': state['messages'] + 2}] \
                or 'approve' not in outline(late)[2] or kinds != ['turn', 'approve', 'answered', 'running', 'result', 'end', 'done'] or call(port, '/api/s/tools')['running']:
            raise SystemExit(f'a page that came in during the turn got {kinds} from {late[:3]}; the page that started it {len(first)} events, it {len(late)}')
        told = call(port, f'/api/s/tools/messages?from={state["messages"]}')
        if [m['participant'] for m in told] != ['user', 'assistant', 'user', 'assistant', 'user', 'assistant'] or words(told[4]) != queued:
            raise SystemExit(f'the turn and the one after it joined the log as {[(m["participant"], words(m)[:20]) for m in told]}')
        r, events = following(port, 'tools', timeout=1)                 # a page following a session no turn runs in hears the session, and no more
        with r:
            heard = [next(events)]
            try:
                heard.append(next(events))
            except TimeoutError:
                pass
        if len(heard) != 1 or heard[0]['state']['running']:
            raise SystemExit(f'a page following a session no turn runs in heard {heard}')

        call(port, '/api/sessions', {'name': 'halt', 'workspace': tempfile.mkdtemp()})   # a session to stop turns in, bash always allowed
        call(port, '/api/s/halt/settings', {'allow': ['bash', 'hang']})

        def stopped(text, at):
            """The turn `text` starts, stopped at the first event `at` takes: its events, and the seconds
            from the stop to the turn's end."""
            r, events = following(port, 'halt')
            with r:
                next(events)
                job, heard, asked = call(port, '/api/s/halt/say', {'text': text})['job'], [], None
                for e in events:
                    heard.append(e)
                    if asked is None and at(e):
                        asked = time.monotonic()
                        call(port, '/api/s/halt/stop', {})
                    if 'end' in e:
                        took = time.monotonic() - asked
                    if e.get('done') == job:
                        return heard, took
        last = lambda: call(port, '/api/s/halt/messages')[-1]
        story = 'stop me ' * 40
        heard, took = stopped(f'echo {story}slowly', lambda e: 'text' in e)   # a reply streaming in ends where it is, and joins the log so
        if {'end': 'Stopped by the user.'} not in heard or took > 1 or not 0 < len(words(last())) < len(story) or any('forming' in e for e in heard):
            raise SystemExit(f'a reply stopped as it streamed ended {[e for e in heard if "end" in e]} {took:.1f} s on, the log has {words(last())[:40]!r}')
        def running(tool):                                              # a call running a tenth of a second: once the reply that makes it has joined the log
            logged = []
            return lambda e: (logged.append(e) if 'logged' in e else None, len(logged) == 2 and not time.sleep(0.1))[1]
        heard, took = stopped('call ' + json.dumps([['bash', {'command': 'sleep 30; echo late'}]]), running('bash'))   # a command running is killed
        if not last()['content'][0]['content'].endswith('[stopped by the user]') or 'late' in last()['content'][0]['content'] or took > 0.6:   # --tool-timeout is 1 s
            raise SystemExit(f'a command stopped as it ran gave {last()["content"]}, the turn ending {took:.1f} s on')
        say(port, 'halt', 'echo next')                                  # the mock answers results and a message together with a reply
        passbacks = seen['passbacks']                                   # a reply's reasoning before its calls goes back with them, as it was
        say(port, 'halt', 'call ' + json.dumps([['bash', {'command': 'echo reasoned'}]]))
        if seen['passbacks'] <= passbacks:
            raise SystemExit('the reasoning before a reply\'s calls never went back with them')
        heard, took = stopped('call ' + json.dumps([['hang', {}]]), running('hang'))   # an MCP call running is left
        if 'stopped by the user' not in last()['content'][0]['content'] or took > 0.6:
            raise SystemExit(f'an MCP call stopped as it ran gave {last()["content"]}, the turn ending {took:.1f} s on')
        say(port, 'halt', 'echo next')
        heard, took = stopped('call ' + json.dumps([['add', {'a': 1, 'b': 1, 'pace': 'slowly'}]]), lambda e: 'calling' in e)   # a call the reply is writing goes
        if [b['type'] for b in last()['content']] != ['text'] or {'end': 'Stopped by the user.'} not in heard:
            raise SystemExit(f'a reply stopped as it wrote a call joined the log as {last()}')
        heard, took = stopped('call ' + json.dumps([['add', {'a': 1, 'b': 1}], ['add', {'a': 2, 'b': 2}]]), lambda e: 'approve' in e)   # calls waiting or yet to run don't
        if [(b['content'], b.get('isError')) for b in last()['content']] != [('Stopped by the user.', True)] * 2 or {'end': 'Stopped by the user.'} not in heard:
            raise SystemExit(f'calls stopped while one waited for an answer: {last()["content"]}')
        if (status := call(port, '/api/status', {}).get('halt')) == 'failed':   # a stop isn't a failure: the sidebar shows what it said, not red
            raise SystemExit(f'a turn the user stopped shows as {status}')
        try:
            call(port, '/api/s/halt/stop', {})
            raise SystemExit('a session no turn runs in took a stop')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        everything = json.loads(Path(root, 'settings.json').read_text())   # a SearXNG server named in settings.json: sessions get web_search
        Path(root, 'settings.json').write_text(json.dumps({**everything, 'search': everything['providers']['default']['base'] + '/'}))
        if 'web_search' not in call(port, '/api/s/halt')['tools']:
            raise SystemExit(f'with a SearXNG server, a session has the tools {call(port, "/api/s/halt")["tools"]}')
        say(port, 'halt', 'echo next')
        say(port, 'halt', 'call ' + json.dumps([['web_search', {'query': 'bees and wasps', 'count': 1}], ['web_search', {'query': 'bees'}], ['web_search', {'query': 'no json'}],
                                                ['web_search', {'query': 'many', 'count': 99}]]))
        found = [(r['content'], r.get('is_error', False)) for r in seen['results'][-1]]
        Path(root, 'settings.json').write_text(json.dumps(everything))
        if found[:2] != [('1. Bees\nhttps://example.com/bees\n2026-07-27 · All about bees and wasps.', False),
                         ('1. Bees\nhttps://example.com/bees\n2026-07-27 · All about bees.\n\n2. Wasps\nhttps://example.com/wasps\nLess about bees.', False)] \
                or 'search.formats' not in found[2][0] or not found[2][1] or found[3][0].count('https://example.com/') != 20 or seen['asked'][-4:] != ['web_search'] * 4:
            raise SystemExit(f'web_search gave {found}, the server asked {seen.get("searched")!r}')
        r, events = following(port, 'tools')                            # a turn that never stops calling tools runs on until the user stops it
        with r:
            next(events)
            job, results, ends = call(port, '/api/s/tools/say', {'text': 'use tools forever'})['job'], 0, []
            for e in events:
                if 'approve' in e:
                    call(port, '/api/s/tools/approve', {'id': e['approve']['id'], 'answer': 'always'})
                results += 'result' in e
                if 'result' in e and results == 70:                     # its first step calls four tools, each after one: 67 steps
                    call(port, '/api/s/tools/stop', {})
                ends += [e['end']] if 'end' in e else []
                if e.get('done') == job:
                    break
        if results < 70 or ends != ['Stopped by the user.']:
            raise SystemExit(f'a turn that never stops calling tools ended {ends} after {results} results')
        settle(port, 'tools')
        compiles = [json.loads(line) for line in Path(root, 'tools', 'compiles.jsonl').read_text().splitlines()]
        if (escalated := sum(c['escalated'] for c in compiles)) > 2:
            raise SystemExit(f'{escalated} of {len(compiles)} compiles ran out of room: memories did not form between steps')
        state = chat(port, 'tools', 24, 1000, window)
        if seen['problems']:
            raise SystemExit(f'the API would reject a request: {seen["problems"][0]}')
        if not seen['tool memories']:
            raise SystemExit('no memory request carried tool calls')
        if state['multiplier'] > (multiplier := baseline.get(timeout=120)) + 0.1:
            raise SystemExit(f'the tool definitions skewed the price multiplier: {state["multiplier"]:.3f}, without them {multiplier:.3f}')
        call(port, '/api/s/tools/settings', {'allow': ['bash']})
        app.terminate()
        app.wait()
        app = start()
        if (allowed := call(port, '/api/s/tools')['settings']['allow']) != ['bash']:
            raise SystemExit(f'after a restart the tools always allowed are {allowed}, not bash, as the page set them')
        if (ids := [m['id'] for m in call(port, '/api/s/tools/messages?to=100')]) != list(range(100)):   # the newest 200 up to 100
            raise SystemExit(f'the messages up to 100 listed as {ids[:3]}…{ids[-3:]}')
        r, events = following(port, 'tools', start=None)                # by default a page hears the log's newest 200 messages, then the session
        with r:
            told = [e['message']['id'] for e in itertools.takewhile(lambda e: 'state' not in e, events)]
        if told != list(range(state['messages'] - 200, state['messages'])):
            raise SystemExit(f'a page following a session of {state["messages"]} messages heard {told[:3]}…{told[-3:]} first')
        r, events = following(port, 'tools')                            # the server stops while a call waits for its answer: Continue goes on
        with r:
            next(events)
            call(port, '/api/s/tools/say', {'text': 'call [["add", {"a": 1, "b": 2}]]'})
            next(e for e in events if 'approve' in e)
        app.kill()
        app.wait()
        app = start()
        say(port, 'tools', None)
        mended = call(port, f'/api/s/tools/messages?from={call(port, "/api/s/tools")["messages"] - 3}')
        if [m['participant'] for m in mended] != ['assistant', 'user', 'assistant'] or not mended[1]['content'][0].get('isError') \
                or 'the server stopped before this call finished' not in mended[1]['content'][0]['content']:
            raise SystemExit(f'a call the server stopped in, then Continue: {mended}')
        return f'{len(seen["results"])} tool steps, {len(seen["asked"])} calls asked to run, {seen["tool memories"]} memory requests with tool calls, {state["messages"]} messages, multiplier {state["multiplier"]:.3f}'
    finally:
        app.terminate()
        mock.shutdown()


def calm(port, *names):
    """Once no turn has run in the sessions for six polls in a row, a tenth of a second apart."""
    still = 0
    for _ in range(300):
        still = 0 if any(call(port, f'/api/s/{n}')['running'] for n in names) else still + 1
        if still == 6:
            return
        time.sleep(0.1)
    raise SystemExit(f'turns still run in {names} after 30 s')


def accompanied(tls, ca) -> str:
    """A session and its companion, made with a goal: it starts on the session's provider and model,
    without a workspace, the goal in its system prompt, Auto on; each declares message, the companion
    finish too. The session's last turn goes to the companion, and each one's turn's end to the other,
    each heading what it hears from the other with how it came, until the companion calls finish, after
    which its answer is the last the session hears. With Auto off, a message waited for comes back as
    the call's result, and one sent while working gets its answer once; nothing more runs after; one
    that comes during a turn's last step, the turn goes on to answer. Auto
    turned on from the page sends the session's last turn, with what it ran, to the companion; a turn
    that fails turns Auto off for both. A session paired already, one paired by the other side, a
    name taken and a missing goal are refused, as is Auto without a companion; a fork has none. Messages
    sent during a turn wait, queued, and can be changed or taken back until they go."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
    quiet = lambda *names: calm(port, *names)
    log = lambda name: [(m['participant'], words(m)) for m in call(port, f'/api/s/{name}/messages') if m['participant'] != 'context']   # context messages aside
    try:
        call(port, '/api/sessions', {'name': 'pair', 'workspace': work})
        say(port, 'pair', 'echo echo echo call [["finish", {}]]')
        settle(port, 'pair')
        before = len(seen['requests'])
        call(port, '/api/s/pair/companion', {'name': 'pal', 'goal': 'Count the bees.'})
        quiet('pair', 'pal')
        finish = 'call [["finish", {}]]'
        reply = lambda text: text.startswith('Reply ')
        pair, pal = [m for m in log('pair') if m[0] != 'context'], [m for m in log('pal') if m[0] != 'context']   # their context messages aside
        if pair[:4] != [('user', 'echo echo echo ' + finish), ('assistant', 'echo echo ' + finish), ('pal', 'pal ended its turn:\n\necho ' + finish), ('assistant', finish)] \
                or [p for p, _ in pair[4:]] != ['pal', 'assistant'] or not pair[4][1].startswith('pal ended its turn:\n\nReply ') or not reply(pair[5][1]):
            raise SystemExit(f'the session heard its companion as {pair}')
        if pal[:3] != [('pair', 'pair ended its turn:\n\necho echo ' + finish), ('assistant', 'echo ' + finish), ('pair', 'pair ended its turn:\n\n' + finish)] \
                or [p for p, _ in pal[3:]] != ['assistant', 'user', 'assistant'] or not reply(pal[5][1]):
            raise SystemExit(f'the companion heard the session as {pal}')
        own, its = call(port, '/api/s/pair')['settings'], call(port, '/api/s/pal')['settings']
        if (own.get('companion'), own.get('auto'), its.get('accompanies'), its.get('auto'), its['workspace']) != ('pal', None, 'pair', None, None) \
                or (its['provider'], its['model']) != (own['provider'], own['model']) or 'Count the bees.' not in its['system']:
            raise SystemExit(f'after finish the session has {own}, its companion {its}')
        declared = {('pal' if 'Count the bees.' in system else 'pair', tuple(t for t in tools if t in ('message', 'finish'))) for system, tools in seen['requests']}
        partners = [[words(m) for m in call(port, f'/api/s/{name}/messages') if m['participant'] == 'context'][-1] for name in ('pair', 'pal')]
        if declared != {('pal', ('message', 'finish')), ('pair', ('message', 'finish'))} or 'Your partner is pal, your companion' not in partners[0] \
                or 'Your partner is pair, the AI doing the work' not in partners[1] or 'finish (only a companion turns Auto off)' not in partners[0]:   # every tool, from the first request
            raise SystemExit(f'the requests declared {declared}, the context messages said {partners}')
        if {s['name']: (s['companion'], s['accompanies']) for s in call(port, '/api/sessions')} != {'pair': ('pal', None), 'pal': (None, 'pair')}:
            raise SystemExit(f'the sessions listed as {call(port, "/api/sessions")}')
        say(port, 'pair', 'call ' + json.dumps([['message', {'text': 'echo the answer', 'wait': True}]]))   # Auto off
        quiet('pair', 'pal')
        answer = [b['content'] for m in call(port, '/api/s/pair/messages')[-2:] for b in m['content'] if b['type'] == 'tool_result']
        if answer != ['pal ended its turn:\n\nthe answer'] or log('pal')[-2:] != [('pair', 'pair asks you, and waits for your answer:\n\necho the answer'), ('assistant', 'the answer')]:
            raise SystemExit(f'a message waited for got {answer}, the companion heard {log("pal")[-2:]}')
        counts = len(log('pair')), len(log('pal'))
        say(port, 'pair', 'call ' + json.dumps([['message', {'text': 'echo noted'}]]))
        quiet('pair', 'pal')
        pair, pal = log('pair')[counts[0]:], log('pal')[counts[1]:]
        if pal != [('pair', 'pair sends you a message while it works:\n\necho noted'), ('assistant', 'noted')] or pair.count(('pal', 'pal ended its turn:\n\nnoted')) != 1 \
                or pair[-1][0] != 'assistant' or len(pair) > 6:
            raise SystemExit(f'a message sent while working: the companion heard {pal}, the session {pair}')
        counts = len(log('pal'))                                        # a message that comes during a turn's last step: the turn goes on to answer it
        call(port, '/api/s/pal/say', {'text': 'echo wait for it, slowly'})
        time.sleep(0.3)
        say(port, 'pair', 'call ' + json.dumps([['message', {'text': 'echo also noted'}]]))
        quiet('pair', 'pal')
        if (pal := log('pal')[counts:]) != [('user', 'echo wait for it, slowly'), ('assistant', 'wait for it, slowly'), ('pair', 'pair sends you a message while it works:\n\necho also noted'), ('assistant', 'also noted')]:
            raise SystemExit(f'a message during a turn\'s last step: the companion\'s log went on {pal}')
        call(port, '/api/s/pair/settings', {'allow': ['bash']})
        say(port, 'pair', 'call ' + json.dumps([['bash', {'command': 'echo refuse once please'}]]).replace(' once', '\\u0020once'))   # the mock refuses only the companion's request
        settle(port, 'pair')
        counts = len(log('pair'))
        state = call(port, '/api/s/pair/auto', {'on': True})
        quiet('pair', 'pal')
        last, ran = log('pal')[-1], 'What pair ran this turn: $ echo refuse once please'
        if last[0] != 'pair' or not last[1].startswith('pair ended its turn:\n\nReply ') or not last[1].endswith(ran) or not state['settings'].get('auto'):
            raise SystemExit(f'Auto on sent the companion {last}')
        if call(port, '/api/s/pair')['settings'].get('auto') or call(port, '/api/s/pal')['settings'].get('auto') or len(log('pair')) != counts:
            raise SystemExit('a companion\'s failed turn left Auto on, or the session went on')
        counts = len(log('pal'))                                        # Auto on while a turn runs: its end goes to the companion once
        call(port, '/api/s/pair/say', {'text': 'echo call [["finish", {"pace": "slowly"}]]'})
        time.sleep(0.3)
        if call(port, '/api/s/pair/auto', {'on': True})['settings'].get('auto') is not True:
            raise SystemExit('Auto did not go on during a turn')
        quiet('pair', 'pal')
        heard = [text for who, text in log('pal')[counts:] if who == 'pair']
        if heard != ['pair ended its turn:\n\ncall [["finish", {"pace": "slowly"}]]'] or call(port, '/api/s/pal')['settings'].get('auto'):
            raise SystemExit(f'Auto on during a turn: the companion heard {heard}')
        call(port, '/api/sessions', {'name': 'lone'})
        for path, wrong in [('pair/companion', {'name': 'pal2', 'goal': 'g'}), ('pal/companion', {'name': 'pal3', 'goal': 'g'}), ('lone/companion', {'name': 'pair', 'goal': 'g'}),
                            ('lone/companion', {'name': 'pal4'}), ('lone/auto', {'on': True})]:
            try:
                call(port, f'/api/s/{path}', wrong)
                raise SystemExit(f'{path} took {wrong}')
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
        if (made := sorted(s['name'] for s in call(port, '/api/sessions'))) != ['lone', 'pair', 'pal']:
            raise SystemExit(f'refused companions made sessions: {made}')
        call(port, '/api/s/pair/fork', {'at': 1, 'name': 'pair-fork'})
        if (forked := call(port, '/api/s/pair-fork')['settings']).get('companion') or forked.get('auto'):
            raise SystemExit(f'a fork of a session with a companion has {forked}')
        call(port, '/api/s/lone/say', {'text': 'echo first, slowly'})   # messages sent during a turn wait, queued: one changed, one taken back
        time.sleep(0.3)
        second, third = (call(port, '/api/s/lone/say', {'text': f'echo {n}'})['job'] for n in ('second', 'third'))
        if call(port, '/api/s/lone')['queued'] != [{'id': second, 'text': 'echo second'}, {'id': third, 'text': 'echo third'}]:
            raise SystemExit(f'queued during a turn: {call(port, "/api/s/lone")["queued"]}')
        call(port, '/api/s/lone/queued', {'id': second, 'text': 'echo second, edited'})
        call(port, '/api/s/lone/queued', {'id': third, 'cancel': True})
        quiet('lone')
        if log('lone') != [('user', 'echo first, slowly'), ('assistant', 'first, slowly'), ('user', 'echo second, edited'), ('assistant', 'second, edited')] or call(port, '/api/s/lone')['queued']:
            raise SystemExit(f'the queued messages went on as {log("lone")}, {call(port, "/api/s/lone")["queued"]} left queued')
        for wrong in ({'id': third, 'cancel': True}, {'id': second, 'text': 'too late'}):   # taken back, or gone to the model
            try:
                call(port, '/api/s/lone/queued', wrong)
                raise SystemExit(f'a queued message took {wrong} once it had gone')
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
        return f'a session and its companion: {len(log("pair"))} and {len(log("pal"))} messages'
    finally:
        app.terminate()
        mock.shutdown()


def presetted(port, root, ca):
    """The presets, on an app whose settings have a provider plain besides default: a preset copied,
    changed and refused as a session's settings are, a session made from one, the provider it's on
    kept, the preset default kept, and, in an app of its own, settings.json from before presets
    upgraded as the app starts."""
    presets = lambda body: call(port, '/api/presets', body)['presets']
    base = call(port, '/api/settings')['presets']['default']
    made = presets({'name': ' roomy ', 'from': 'default', 'set': {'provider': 'plain', 'model': 'mock-2', 'system': 'be roomy', 'config': {'recent_window_tokens': 999}}})['roomy']
    if made != (expected := {**base, 'provider': 'plain', 'model': 'mock-2', 'system': 'be roomy', 'config': {**base['config'], 'recent_window_tokens': 999}}):
        raise SystemExit(f'a copy of the preset default, with changes, is {made}')
    presets({'name': 'roomy', 'set': {'window': base['window'] * 2}})   # changed as a session's settings change
    workspace = tempfile.mkdtemp()
    if (fresh := call(port, '/api/sessions', {'name': 'roomy-made', 'preset': 'roomy', 'workspace': workspace})['settings']) != {**expected, 'window': base['window'] * 2, 'workspace': workspace}:
        raise SystemExit(f'a session made from the preset roomy has the settings {fresh}')
    for wrong in [{'name': 'roomy', 'set': {'fold_to': base['fold_above'] + 1}},   # what a session's settings can't take
                  {'name': 'roomy', 'set': {'provider': 'nowhere'}},
                  {'name': 'roomy', 'from': 'default'},       # a copy over a preset there is
                  {'name': 'other', 'from': 'nowhere'},       # a copy of one there isn't
                  {'name': 'nowhere', 'set': {'system': 'x'}},   # a change to one there isn't
                  {'name': ' ', 'from': 'default'},
                  {'name': 'default', 'delete': True}]:       # the one a session not given another starts from
        try:
            call(port, '/api/presets', wrong)
            raise SystemExit(f'the presets took {wrong}')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
    try:
        call(port, '/api/settings', {'name': 'plain', 'delete': True})
        raise SystemExit('a provider a preset is on was deleted')
    except urllib.error.HTTPError as error:
        if error.code != 400 or 'roomy' not in json.loads(error.read())['error']:
            raise
    try:
        call(port, '/api/sessions', {'name': 'unmade', 'preset': 'nowhere'})
        raise SystemExit('a session started from a preset there isn\'t')
    except urllib.error.HTTPError as error:
        if error.code != 400 or Path(root, 'unmade').exists():
            raise
    if 'roomy' in presets({'name': 'roomy', 'delete': True}) or call(port, '/api/s/roomy-made')['settings']['system'] != 'be roomy':
        raise SystemExit('a preset deleted is still there, or took the settings of a session made from it')
    written, old_root, old_port = json.loads(Path(root, 'settings.json').read_text()), tempfile.mkdtemp(), free_port()
    written['defaults'] = written.pop('presets')['default'] | {'system': 'from before presets'}   # settings.json from before presets
    Path(old_root, 'settings.json').write_text(json.dumps(written))
    old_app = launch(old_root, old_port, ca)                        # which, as the app starts, has its defaults as the preset default
    try:
        kept = call(old_port, '/api/sessions', {'name': 'kept'})['settings']['system']
        upgraded, mode = json.loads(Path(old_root, 'settings.json').read_text()), os.stat(os.path.join(old_root, 'settings.json')).st_mode & 0o777
    finally:
        old_app.terminate()
        old_app.wait()   # gone, so the next launch has its port
    if kept != 'from before presets' or upgraded != {**{k: v for k, v in written.items() if k != 'defaults'}, 'presets': {'default': written['defaults']}} or mode != 0o600:
        raise SystemExit(f'settings.json from before presets, as the app started, became {upgraded} (mode {mode:o}), and a session made then has the system prompt {kept!r}')
    both = {**upgraded, 'defaults': {**written['defaults'], 'system': 'beside presets'}}   # defaults beside presets, as only a hand could write: left as they are
    Path(old_root, 'settings.json').write_text(json.dumps(both))
    launch(old_root, old_port, ca).terminate()
    if json.loads(Path(old_root, 'settings.json').read_text()) != both:
        raise SystemExit('settings.json with presets and defaults both had them changed as the app started')


def drafted(port, root):
    """The message the user is writing to a session, kept as its draft: none at first, then each text
    saved, as it was, until it's emptied; one that can't be read starts empty."""
    call(port, '/api/sessions', {'name': 'drafting'})
    draft = lambda: call(port, '/api/s/drafting')['draft']
    if draft() != '':
        raise SystemExit(f'a new session has the draft {draft()!r}')
    text = 'half a thought,\n  then "more" — ünïcode'
    call(port, '/api/s/drafting/draft', {'text': text})
    path = Path(root, 'drafting', 'draft.json')
    if draft() != text or json.loads(path.read_text()) != text or os.stat(path).st_mode & 0o777 != 0o600:
        raise SystemExit(f'a draft saved is {draft()!r}, its file {path.read_text()!r}, mode {os.stat(path).st_mode & 0o777:o}')
    call(port, '/api/s/drafting/draft', {'text': ''})
    if draft() != '':
        raise SystemExit(f'a draft emptied is {draft()!r}')
    for path_, wrong in [('/api/s/drafting/draft', {}), ('/api/s/nowhere/draft', {'text': 'x'})]:   # without its text, and for a session there isn't
        try:
            call(port, path_, wrong)
            raise SystemExit(f'{path_} took {wrong}')
        except urllib.error.HTTPError as error:
            if error.code != 400 or Path(root, 'nowhere').exists():
                raise
    path.write_text('not JSON')
    if draft() != '':
        raise SystemExit('a draft that can\'t be read did not start empty')


def transcribed(port, root, base):
    """Record's server side (transcription.rs): without a key it says to add one; a key saved, never
    blank, the page sees only as there being one, in a file only its user can read, beside where a
    first run says keys and the WebSocket are and its transcription_config; each open asks for a key
    that lasts a minute, with the API key, where settings.json says, and gives the page the URL with it
    and the transcription_config; a key Speechmatics refuses says so."""
    def refused(path, body, words):
        try:
            call(port, path, body)
        except urllib.error.HTTPError as error:
            if error.code == 400 and words in json.loads(error.read())['error']:
                return
            raise
        raise SystemExit(f'{path} took {body}')
    if (shown := call(port, '/api/settings')['transcription']) != {'key': False}:
        raise SystemExit(f'without a key, the transcription shows as {shown}')
    sandbox = call(port, '/api/settings')['sandbox']   # the sandbox's folders, which the page edits: each once, absolute or from ~/, none both
    refused('/api/sandbox', {'ro': ['data'], 'rw': []}, 'an absolute path, or one from ~/')
    refused('/api/sandbox', {'ro': ['/srv'], 'rw': ['/srv/']}, 'both read-only and read-write')
    refused('/api/sandbox', {'ro': '/srv', 'rw': []}, 'as a list')
    changed = call(port, '/api/sandbox', {'ro': [*sandbox['ro'], ' /srv/models/ ', '/srv/models', '', '~/data'], 'rw': ['/tmp'], 'network': False})['sandbox']
    if changed != {'ro': [*sandbox['ro'], '/srv/models', '~/data'], 'rw': ['/tmp'], 'network': False} or json.loads(Path(root, 'settings.json').read_text())['sandbox'] != changed:
        raise SystemExit(f'the sandbox, changed, shows as {changed}, settings.json has {json.loads(Path(root, "settings.json").read_text())["sandbox"]}')
    call(port, '/api/sandbox', sandbox)
    searching = call(port, '/api/settings')['search']   # what web_search asks: a SearXNG server, a ChatGPT account, or nothing
    refused('/api/search', {'search': 'default'}, 'or a ChatGPT account')   # a provider, but not a ChatGPT account's
    refused('/api/search', {'search': 'ftp://example'}, 'or a ChatGPT account')
    if call(port, '/api/search', {'search': ' '})['search'] is not None or call(port, '/api/search', {'search': 'http://localhost:1/'})['search'] != 'http://localhost:1/':
        raise SystemExit('the search setting does not take a blank, or a SearXNG address')
    call(port, '/api/search', {'search': searching})
    refused('/api/transcription/open', {}, 'add a Speechmatics API key')
    refused('/api/transcription', {'key': ' '}, 'a Speechmatics API key')
    if (shown := call(port, '/api/transcription', {'key': 'wrong-key'})['transcription']) != {'key': True} or 'wrong-key' in json.dumps(call(port, '/api/settings')):
        raise SystemExit(f'with a key, the transcription shows as {shown}')
    path = Path(root, 'settings.json')
    everything = json.loads(path.read_text())
    first = {'key': 'wrong-key', 'url': 'wss://global.rt.speechmatics.com/v2', 'keys': 'https://mp.speechmatics.com/v1/jwts?type=rt',
             'config': {'language': 'en', 'model': 'enhanced', 'diarization': 'speaker', 'enable_partials': True, 'max_delay': 2}}
    if everything['transcription'] != first or os.stat(path).st_mode & 0o777 != 0o600:
        raise SystemExit(f'settings.json has the transcription {everything["transcription"]}, mode {os.stat(path).st_mode & 0o777:o}')
    everything['transcription'].update(keys=f'{base}/v1/jwts?type=rt', config={'language': 'cy', 'diarization': 'none'})
    path.write_text(json.dumps(everything))
    refused('/api/transcription/open', {}, 'HTTP 401')
    call(port, '/api/transcription', {'key': ' speech-key '})
    opened = call(port, '/api/transcription/open', {})
    if opened != {'url': 'wss://global.rt.speechmatics.com/v2?jwt=short-2', 'config': {'language': 'cy', 'diarization': 'none'}} or seen['jwts'][-1] != ('/v1/jwts?type=rt', 'Bearer speech-key', {'ttl': 60}):
        raise SystemExit(f'an open gave {opened}, after asking {seen["jwts"][-1]}')


def secured(ca):
    """--https: the page and its API over TLS too, beside plain HTTP, on a certificate its host gets the
    first time it's served (self-signed, for the host and localhost, its key only its user's to read)
    and keeps across restarts, another host getting its own; a session's stream comes through it, it
    answers only its own host, and plain HTTP to its port is sent on to https:// at the same path."""
    root, port, tls_port = tempfile.mkdtemp(), free_port(), free_port()
    flags = ('--https', f'127.0.0.1:{tls_port}')
    cert, key = Path(root, 'https-127.0.0.1.crt'), Path(root, 'https-127.0.0.1.key')
    app = launch(root, port, ca, *flags)
    try:
        names = ssl._ssl._test_decode_cert(str(cert))['subjectAltName']
        if names != (('IP Address', '127.0.0.1'), ('DNS', 'localhost')) or os.stat(key).st_mode & 0o777 != 0o600:
            raise SystemExit(f'--https made a certificate for {names}, its key mode {os.stat(key).st_mode & 0o777:o}')
        trusted = ssl.create_default_context(cafile=str(cert))
        def secure(path, body=None, host=None):
            headers = {'x-connectome': '1', **({'host': host} if host else {})}
            request = urllib.request.Request(f'https://127.0.0.1:{tls_port}{path}', data=body and json.dumps(body).encode(), headers=headers)
            return urllib.request.urlopen(request, context=trusted, timeout=10)
        if b'<title>Connectome</title>' not in secure('/').read():
            raise SystemExit('--https served no page')
        secure('/api/sessions', {'name': 'secure'}).read()
        with secure('/api/s/secure/stream') as stream:
            if 'state' not in json.loads(stream.readline()):
                raise SystemExit('a session followed over --https sent no state first')
        try:
            secure('/', host='elsewhere.example')
            raise SystemExit('--https answered a request for another host')
        except urllib.error.HTTPError as error:
            if error.code != 403:
                raise
        with socket.create_connection(('127.0.0.1', tls_port), timeout=10) as plain:   # http:// to its port, as an address typed without https://
            plain.sendall(f'GET /x?y#z HTTP/1.1\r\nhost: 127.0.0.1:{tls_port}\r\n\r\n'.encode())
            answer = plain.makefile('rb').read().decode()
        if not answer.startswith('HTTP/1.1 301') or f'location: https://127.0.0.1:{tls_port}/x?y#z\r\n' not in answer:
            raise SystemExit(f'plain HTTP to --https\'s port was answered {answer!r}')
    finally:
        app.kill()
        app.wait()
    made = cert.read_bytes()
    app = launch(root, port, ca, *flags)
    app.kill()
    app.wait()
    if cert.read_bytes() != made:
        raise SystemExit('--https made a new certificate at a restart')
    app = launch(root, port, ca, '--https', f'localhost:{tls_port}')   # another host: a certificate of its own
    app.kill()
    names = ssl._ssl._test_decode_cert(str(Path(root, 'https-localhost.crt')))['subjectAltName']
    if names != (('DNS', 'localhost'), ('IP Address', '127.0.0.1')) or cert.read_bytes() != made:
        raise SystemExit(f'--https on localhost made a certificate for {names}, and 127.0.0.1\'s {"stayed" if cert.read_bytes() == made else "changed"}')


def foldered(port):
    """The folders offered as a workspace path is typed: those it can go on to, by name, hidden ones
    only once it starts one, never files, the first 100; none for a path without a /; ~/ the home
    folder."""
    top = tempfile.mkdtemp()
    for name in ['beta', 'alps', 'alpha', '.hidden', *(f'many/{n:03}' for n in range(105))]:
        os.makedirs(os.path.join(top, name))
    Path(top, 'afile').write_text('')
    cases = {f'{top}/al': [f'{top}/alpha/', f'{top}/alps/'], f'{top}/': [f'{top}/alpha/', f'{top}/alps/', f'{top}/beta/', f'{top}/many/'],
             f'{top}/.': [f'{top}/.hidden/'], f'{top}/nothing': [], f'{top}/afile/': [], 'no slash': [],
             f'{top}/many/': [f'{top}/many/{n:03}/' for n in range(100)]}
    for path, expected in cases.items():
        if (offered := call(port, '/api/folders', {'path': path})) != expected:
            raise SystemExit(f'typing {path} offered {offered[:5]}, not {expected[:5]}')
    home = call(port, '/api/folders', {'path': '~/'})
    if not home or not all(f.startswith('~/') and os.path.isdir(os.path.expanduser(f)) for f in home):
        raise SystemExit(f'typing ~/ offered {home[:5]}')


def circled(port, root):
    """A reply whose reasoning goes round in circles stops once it repeats a stretch of itself, and its
    turn goes on from it by itself, its reasoning carried back; replies that go round each time end
    their turn at the third."""
    log = lambda name='circles': [m for line in Path(root, name, 'messages.jsonl').read_text().splitlines() if (m := json.loads(line))['participant'] != 'context']   # context messages aside
    circle = lambda m: [b['type'] for b in m['content']] == ['thinking'] and 2000 <= len(m['content'][0]['thinking'].encode()) < len((CIRCLE * 6).encode()) \
        and m['content'][0]['thinking'] == (CIRCLE * 6)[:len(m['content'][0]['thinking'])]   # stopped once round, as far as it came
    call(port, '/api/sessions', {'name': 'circles'})
    before = len(seen['prefilled'])
    say(port, 'circles', 'think in circles')
    told = log()
    if [m['participant'] for m in told] != ['user', 'assistant', 'assistant'] or not circle(told[1]) or told[2]['content'] != [{'type': 'text', 'text': ' and so the story ends.'}] \
            or seen['prefilled'][before:] != [told[1]['content']]:   # the reasoning as the log has it
        raise SystemExit(f'reasoning in circles: the log holds {[(m["participant"], str(m["content"])[:60]) for m in told]}, the next request went on from {str(seen["prefilled"][before:])[:120]}')
    try:
        say(port, 'circles', 'think in circles for good')
        raise SystemExit('reasoning that went round in circles each time went on')
    except SystemExit as stopped:
        if 'repeated itself word for word, 3 times in a row' not in str(stopped):
            raise
    told = log()[3:]
    if [m['participant'] for m in told] != ['user'] + ['assistant'] * 3 or not all(circle(m) for m in told[1:]) or seen['prefilled'][before + 1:] != [told[1]['content'], told[2]['content']]:
        raise SystemExit(f'reasoning in circles for good: the log holds {[(m["participant"], str(m["content"])[:60]) for m in told]}, each next request going on from the reply before')
    call(port, '/api/sessions', {'name': 'snipped'})                 # a reply cut short once its text began: Continue goes on from its text alone, as before
    try:
        say(port, 'snipped', 'think it over, but cut off once')
        raise SystemExit('a reply whose stream was cut off went on as whole')
    except SystemExit as cut:
        if 'the reply is kept as far as it came' not in str(cut):
            raise
    say(port, 'snipped', None)
    if [b['type'] for b in seen['prefilled'][-1]] != ['text']:
        raise SystemExit(f'Continue after a reply cut short in its text went on from {seen["prefilled"][-1]}')
    call(port, '/api/sessions', {'name': 'between'})                 # loops with a call between them aren't in a row: the turn goes on to its answer
    say(port, 'between', 'circles between calls')
    if (kinds := [[b['type'] for b in m['content']] for m in log('between')]) != [['text'], ['thinking'], ['tool_use'], ['tool_result'], ['thinking'], ['thinking'], ['text']]:
        raise SystemExit(f'loops with a call between them: the log holds {kinds}')


def unmarked(value):
    """A request's JSON without its cache breakpoints, which move from request to request."""
    if isinstance(value, dict):
        return {k: unmarked(v) for k, v in value.items() if k != 'cache_control'}
    return [unmarked(v) for v in value] if isinstance(value, list) else value


def spliced(tls, ca) -> str:
    """A session ticked to splice in its settings, or made from a preset that is (KV-SPLICE.md; off in a
    first run's preset, and a provider's splice from before sessions had theirs counts for nothing and
    goes at the next write of settings.json): before a request that
    doesn't go on from the last one (the context folded) and before each memory request that recalls a
    memory, the server is asked to build the request's cache from pieces of cached conversations, then
    sent the request itself; each memory's text comes from the reply that wrote it, each message's from
    the session's last request, and every piece starts at a text that occurs once in the request. A
    memory request copies only the memories it recalls: what it summarizes, its chunk's messages or a
    merge's members (L1s as recall pairs), is prefilled. Memory requests carry the session's system
    prompt. After a restart, a fold is spliced from the last request before it, known again from the log.
    A splice that fails leaves the turn as it was; ticked off, the session splices no more, and a request
    that sends images, which the server can't splice, isn't.
    The costs log keeps what each splice came to."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--no-bash')
    seen['wire'], system = [], 'You keep a lighthouse.'

    def turns(n, at, name='spliced'):
        for t in range(at, at + n):
            said = 4 if t == 5 else t                                    # the fifth message says the fourth's again
            say(port, name, f'Message {said}: ' + ' '.join(f'word{said}x{i}' for i in range(80)))   # a turn that fails fails the part
            settle(port, name)
    try:
        configure(root, f'https://localhost:{mock_port}/v1', 7000, 400, 200)   # its splices go to /kv/splice; 5800 before the job tools, whose 658 tokens, priced
        # densely as tool JSON while the mock counts a quarter of the bytes, keep its calibration from arming, so its contexts price higher too
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['presets']['default']['questions'] = False
        everything['providers']['default']['splice'] = True                 # as the provider's tick was saved before sessions had theirs
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'spliced'})
        if everything['presets']['default'].get('splice') is not False or call(port, '/api/s/spliced')['settings'].get('splice') is not False:
            raise SystemExit(f'a first run\'s preset splices ({everything["presets"]["default"].get("splice")}), or a session made from it does')
        call(port, '/api/s/spliced/settings', {'system': system, 'splice': True})
        if json.loads(Path(root, 'spliced', 'session_settings.json').read_text()).get('splice') is not True:
            raise SystemExit('the session ticked to splice does not')
        memory = lambda r: 'Write the memory' in json.dumps(r['messages'][-1]) or 'consolidate' in json.dumps(r['messages'][-1])
        texts = lambda r: [c['text'] if 'text' in c else c['content'] for m in r['messages'] for b in m['content'] for c in [b, *(b['content'] if isinstance(b.get('content'), list) else [])] if c['type'] == 'text' or isinstance(c.get('content'), str)]
        asks = re.compile(r'\[CM\] Recall memory L(\d+)-\d+\.')

        def recalled(r):
            """A memory request's recall answers: those it recalls, and a merge's members, which a merge into
            L<n> shows as pairs a level below n (an L1's request shows none)."""
            into, kept, members = re.search(r'into a single L(\d+) memory', json.dumps(r['messages'][-1])), [], []
            for question, answer in zip(r['messages'], r['messages'][1:]):
                for b in question['content']:
                    if b['type'] == 'text' and (asked := asks.fullmatch(b['text'])):
                        said = next(a['text'] for a in answer['content'] if a['type'] == 'text').strip()   # its first: a chunk's assistant message may follow in the same message
                        (members if into and int(asked[1]) < int(into[1]) else kept).append(said)
            return kept, members

        def check(wire):
            """The requests and splices in `wire`, one session's, checked: what was spliced, the members of
            merges shown as recall pairs, and the merges that showed their chunks raw."""
            main, splices, merged, raw = None, {'main': 0, 'memory': 0}, 0, 0
            for i, (kind, sent) in enumerate(wire):
                if kind == 'messages':
                    if not memory(sent):
                        extends = main is not None and unmarked(sent['messages'][:len(main['messages'])]) == unmarked(main['messages'])
                        if main is not None and (wire[i - 1][0] == 'splice') == extends:
                            raise SystemExit(f'a request that {"goes on from" if extends else "does not go on from"} the last one was {"" if extends else "not "}spliced first')
                        main = sent
                        continue
                    if sent.get('system') != system:
                        raise SystemExit(f'a memory request\'s system prompt: {sent.get("system")!r}')
                    raw += 'consolidate' in json.dumps(sent['messages'][-1]) and any(t.startswith('Message ') for t in texts(sent))
                    if (wire[i - 1][0] == 'splice') != bool(recalled(sent)[0]):
                        raise SystemExit(f'a memory request that recalls {len(recalled(sent)[0])} memories was {"" if wire[i - 1][0] == "splice" else "not "}spliced first')
                    continue
                request, sources, pieces = sent['request'], sent['sources'], sent['pieces']
                following = wire[i + 1][1] if i + 1 < len(wire) and wire[i + 1][0] == 'messages' else {}
                if sent['format'] != 'anthropic' or any(request.get(k) != following.get(k) for k in ('messages', 'system', 'tools')) or not pieces:
                    raise SystemExit(f'a splice of {len(pieces)} pieces in {sent["format"]} for a request other than the one sent next')
                splices['memory' if memory(request) else 'main'] += 1
                for piece in pieces:
                    source, everywhere = sources[piece['src']], [text for text in texts(request) if piece['anchor'] in text]
                    if 'reply' in source and (not source['reply'].startswith('I remember stretch') or piece['anchor'] != source['reply'].strip()):
                        raise SystemExit(f'a piece {piece["anchor"][:40]!r} from the reply {source["reply"][:40]!r}')
                    if 'request' in source and unmarked(source['request']['messages']) != unmarked(main['messages']):
                        raise SystemExit('a piece from a request other than the session\'s last')
                    if len(everywhere) != 1 or everywhere[0].count(piece['anchor']) != 1:
                        raise SystemExit(f'a piece starts at {piece["anchor"][:40]!r}, in the request {len(everywhere)} times')
                mine, before = texts(request), texts(main)               # where they first differ, a text at a time, as the app finds it
                changed = next((k for k in range(len(mine)) if k >= len(before) or mine[k] != before[k]), len(mine))
                after = [text.strip() for text in mine[changed:]]
                if not memory(request) and (not any('reply' in s for s in sources) or any(p['anchor'] not in after for p in pieces)):   # what changed, each memory from its reply
                    raise SystemExit(f'a fold\'s splice copies no memory, or a text from before where its request changed: {[p["anchor"][:30] for p in pieces if p["anchor"] not in after]}')
                if not memory(request) and (missing := {text for text in after if (text in json.dumps(main) or text.startswith('I remember')) and texts(request).count(text) == 1} - {p['anchor'] for p in pieces}):
                    raise SystemExit(f'a fold\'s splice copies none of {sorted(missing)[0][:40]!r} and {len(missing) - 1} more of its new memories and the texts the last request had')
                if memory(request):
                    kept, members = recalled(request)
                    merged += len(members)
                    if {p['anchor'] for p in pieces} != set(kept) or any('reply' not in sources[p['src']] for p in pieces):
                        raise SystemExit(f'a memory request\'s splice copies {sorted(p["anchor"][:30] for p in pieces)}, not the {len(kept)} memories it recalls ({len(members)} merged, prefilled)')
            return splices, merged, raw
        turns(16, 0)
        wire = seen['wire']
        app.terminate()                                                  # a restart: the last request is known again from the log,
        app.wait()                                                       # so a fold right after it is spliced as one would be before
        restarted, last = len(wire), next(r for kind, r in reversed(wire) if kind == 'messages' and not memory(r))
        app = launch(root, port, ca, '--no-bash')
        state = call(port, '/api/s/spliced')                            # its next request folds a little, keeping messages the last had
        call(port, '/api/s/spliced/settings', {'fold_above': state['armed'] + state['overhead'] - 100, 'fold_to': state['armed'] + state['overhead'] - 300})
        turns(1, 50)
        folded = [s for kind, s in wire[restarted:] if kind == 'splice' and not memory(s['request'])]
        if not folded or not any('request' in source and unmarked(source['request']['messages']) == unmarked(last['messages']) for source in folded[0]['sources']):
            rebuilt = next((source['request']['messages'] for source in folded[0]['sources'] if 'request' in source), []) if folded else []
            k = next((k for k, (a, b) in enumerate(zip(unmarked(rebuilt), unmarked(last['messages']))) if a != b), min(len(rebuilt), len(last['messages'])))
            raise SystemExit(f'after a restart, the first fold was spliced {len(folded)} times, none from the last request before it: {len(rebuilt)} messages, '
                             f'not {len(last["messages"])}, differing at {k}: {str(rebuilt[k:k + 1])[:500]} against {str(last["messages"][k:k + 1])[:500]}')
        splices, merged, _ = check(wire)
        if not splices['main'] or not splices['memory'] or not merged:
            raise SystemExit(f'splices before {splices["main"]} folded requests and {splices["memory"]} memory requests; {merged} members of merges prefilled')
        seen['wire'] = []                                                # merged by count, a merge shows its L1s' chunks raw, prefilled too
        call(port, '/api/presets', {'name': 'splicing', 'from': 'default', 'set': {'splice': True}})   # a session made from a preset that splices does
        if 'splice' in json.loads(Path(root, 'settings.json').read_text())['providers']['default']:
            raise SystemExit('settings.json keeps a provider\'s splice once written again')
        call(port, '/api/sessions', {'name': 'counted', 'preset': 'splicing'})
        call(port, '/api/s/counted/settings', {'system': system, 'config': {'merge_by_count': True, 'merge_threshold': 3}})
        turns(16, 0, 'counted')
        _, _, counted = check(seen['wire'])
        seen['wire'] = wire
        if not counted:
            raise SystemExit('no merge by count showed its chunks raw')
        seen['splice down'], called = True, len(wire)                    # down: the turns go on as before
        turns(4, 16)
        seen['splice down'], imaging = False, len(wire)                  # an image in the context
        Path(work, 'dot.png').write_bytes(b'\x89PNG\r\n\x1a\nfake')
        call(port, '/api/s/spliced/settings', {'workspace': work, 'images': True, 'allow': ['read_image']})
        say(port, 'spliced', 'call ' + json.dumps([['read_image', {'path': 'dot.png'}]]))
        turns(3, 30)
        imaged = lambda r: '"type": "image"' in json.dumps(r)
        if not any(kind == 'messages' and imaged(r) for kind, r in wire[imaging:]) or any(kind == 'splice' and imaged(s) for kind, s in wire):
            raise SystemExit(f'no request sent an image, or a splice had one; read_image gave {str(seen["results"][-4:])[:400]}')
        call(port, '/api/s/spliced/settings', {'splice': False})
        ticked_off = len(wire)
        turns(6, 40)
        if any(kind == 'splice' for kind, _ in wire[ticked_off:]) or not any(kind == 'messages' and memory(r) and r.get('system') == system for kind, r in wire[ticked_off:]):
            raise SystemExit('a session ticked off still splices, or its memory requests lost the system prompt')
        logged = [s for line in Path(root, 'spliced', 'costs.jsonl').read_text().splitlines() for s in json.loads(line).get('spliced', [])]
        down = [s for s in logged if 'error' in s]
        if len(logged) != sum(kind == 'splice' for kind, _ in wire) or not down or any(s['error'] != 'HTTP 500: {"error": "the splicer is down"}' for s in down) \
                or any((s['placed'], s['built'], s['t_ms']) != (s['pieces'], 100, 3) for s in logged if 'error' not in s) or len(down) != sum(kind == 'splice' for kind, _ in wire[called:imaging]):
            raise SystemExit(f'the costs log keeps splices {logged[:3]}, {len(down)} of them failed')
        return f'{splices["main"]} folded requests and {splices["memory"]} memory requests spliced first ({merged} members of merges prefilled), {len(down)} splices failed'
    finally:
        app.terminate()
        mock.shutdown()


def queued(tls, ca) -> str:
    """A message sent while a turn's call waits for the user's answer stays queued, the user's to change,
    until the call has run; then it joins the turn after the call's result, each queued message its own,
    the pages told at once, and the next step answers it, in the same turn. (A message sent while a turn answers without calls
    waits for its end, a turn of its own: accompanied's lone session.)"""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    try:
        configure(root, f'https://localhost:{mock_port}', 20000, 2000, 1000)
        call(port, '/api/sessions', {'name': 'waiting', 'workspace': work})
        texts, heard = ['First message queued while a call waits', 'Second message queued while a call waits'], []
        r, events = following(port, 'waiting')
        with r:
            next(events)
            job = call(port, '/api/s/waiting/say', {'text': 'call ' + json.dumps([['bash', {'command': 'echo ran'}]])})['job']
            for e in events:
                heard.append(e)
                if 'approve' in e:
                    draft = call(port, '/api/s/waiting/say', {'text': 'a draft'})['job']
                    second = call(port, '/api/s/waiting/say', {'text': texts[1]})['job']
                    call(port, '/api/s/waiting/queued', {'id': draft, 'text': texts[0]})   # still the user's to change while the call waits
                    if (waiting := call(port, '/api/s/waiting')['queued']) != [{'id': draft, 'text': texts[0]}, {'id': second, 'text': texts[1]}]:
                        raise SystemExit(f'while the call waited, the queue was {waiting}')
                    call(port, '/api/s/waiting/approve', {'id': e['approve']['id'], 'answer': 'allow'})
                if e.get('done') == job:
                    break
        told, state = call(port, '/api/s/waiting/messages?from=0'), call(port, '/api/s/waiting')
        kinds = [(m['participant'], [b['type'] for b in m['content'] if b['type'] != 'thinking']) for m in told]
        if kinds != [('context', ['text', 'context_state']), ('user', ['text']), ('assistant', ['text', 'tool_use']), ('user', ['tool_result']), ('user', ['text']), ('user', ['text']), ('assistant', ['text'])] \
                or [words(m) for m in told[4:6]] != texts or not words(told[6]).startswith('Reply') or state['queued'] or state['running'] \
                or {'logged': 6} not in heard or heard.index({'logged': 6}) > next(i for i, e in enumerate(heard) if 'text' in e and i > heard.index({'logged': 4})):   # told before the reply to them streams
            raise SystemExit(f'messages queued while a call waited joined the log as {[(m["participant"], words(m)[:24]) for m in told]}, the queue {state["queued"]}')
        return 'messages queued while a call waited joined its turn after the result'
    finally:
        app.terminate()
        mock.shutdown()


def moved(tls, ca) -> str:
    """Sessions moved to another root, the app started on it: a fork, and a fork of it, still share
    their parents' messages, their fork.json naming each parent by its path relative to the fork's. A
    fork.json from before, naming its parent by its old absolute path, is repaired as it's read, to the
    session of that name beside the fork, past an empty folder at the old path (as opening a stale path
    once left behind). A fork whose parent is nowhere (named by an absolute path, where only an empty
    folder stands and none of its name beside the fork, or by a relative path where nothing is) is
    listed with the rest, and reading it says where its parent was looked for, without making a folder
    there."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--no-bash')
    try:
        configure(root, f'https://localhost:{mock_port}', 20000, 2000, 1000)
        call(port, '/api/sessions', {'name': 'trunk'})
        for t in range(3):
            say(port, 'trunk', f'echo trunk {t}')
        call(port, '/api/s/trunk/fork', {'at': 3, 'name': 'twig'})
        say(port, 'twig', 'echo on the twig')
        call(port, '/api/s/twig/fork', {'at': 5, 'name': 'leaf'})
        call(port, '/api/s/trunk/fork', {'at': 1, 'name': 'lost'})
        call(port, '/api/s/trunk/fork', {'at': 1, 'name': 'orphan'})
        before = {name: call(port, f'/api/s/{name}/messages?from=0') for name in ('trunk', 'twig', 'leaf')}
        parents = lambda at: {name: json.loads(Path(at, name, 'fork.json').read_text())['parent'] for name in ('twig', 'leaf', 'lost')}
        if parents(root) != {'twig': '../trunk', 'leaf': '../twig', 'lost': '../trunk'}:
            raise SystemExit(f'forks name their parents {parents(root)}')
    finally:
        app.terminate()
        app.wait()
    new, port, gone = os.path.join(tempfile.mkdtemp(), 'moved'), free_port(), os.path.join(tempfile.mkdtemp(), 'gone')
    shutil.move(root, new)
    for name, parent in (('twig', os.path.join(root, 'trunk')), ('lost', gone), ('orphan', '../nowhere')):   # twig's and lost's as fork.json named a parent before
        meta = Path(new, name, 'fork.json')
        meta.write_text(json.dumps({**json.loads(meta.read_text()), 'parent': parent}))
    for empty in (Path(root, 'trunk'), Path(gone)):                     # empty folders a stale path left
        empty.mkdir(parents=True)
    app = launch(new, port, ca, '--no-bash')
    try:
        after = {name: call(port, f'/api/s/{name}/messages?from=0') for name in ('trunk', 'twig', 'leaf')}
        if after != before or len(after['leaf']) != 6:
            raise SystemExit(f'moved, the sessions hold {[len(m) for m in after.values()]} messages, not {[len(m) for m in before.values()]}')
        if parents(new) != {'twig': '../trunk', 'leaf': '../twig', 'lost': gone} or os.listdir(Path(root, 'trunk')) or os.listdir(gone):
            raise SystemExit(f'moved, the forks name their parents {parents(new)}')
        listed = {s['name']: s['messages'] for s in call(port, '/api/sessions')}
        if (listed.get('lost'), listed.get('orphan')) != (2, 2):
            raise SystemExit(f'forks whose parents are nowhere are listed {listed}')
        for name, expected in (('lost', f'{gone}, isn\'t there, nor a session of its name beside the fork'), ('orphan', 'the fork\'s parent, ../nowhere, isn\'t there')):
            r, events = following(port, name, start=None)
            with r:
                told = next(events).get('broken', '')
            if expected not in told or os.path.exists(os.path.join(new, 'nowhere')):
                raise SystemExit(f'reading {name}, whose parent is nowhere, told {told!r}')
        return 'a moved fork and its fork kept their histories, an old fork.json was repaired, a lost parent was named'
    finally:
        app.terminate()
        mock.shutdown()
        shutil.rmtree(root, ignore_errors=True)


def chatted(turns, tls, ca, baseline) -> str:
    """The long chat, the fork and the settings; the main session's price multiplier goes to `baseline`."""
    mock_port, plain_port, port, root = free_port(), free_port(), free_port(), tempfile.mkdtemp()
    mock, plain = serve(mock_port, tls), serve(plain_port)
    app = launch(root, port, ca)
    try:
        configure(root, f'https://localhost:{mock_port}', WINDOW, 1948, 487)
        call(port, '/api/sessions', {'name': 'main'})
        state = chat(port, 'main', turns, 0)
        if abs(state['multiplier'] - 1) < 0.01:
            raise SystemExit(f'the price multiplier ({state["multiplier"]}) never calibrated to the prompt sizes the API reports')
        baseline.put(state['multiplier'])
        costs = [json.loads(line) for line in Path(root, 'main', 'costs.jsonl').read_text().splitlines()]   # each step's, each memory round's
        sums = {what: {k: sum(c['used'][k] for c in costs if c['for'] == what) for k in ('cost', 'input', 'cached', 'output')} for what in ('reply', 'memories')}
        sums['total'] = {k: sums['reply'][k] + sums['memories'][k] for k in sums['reply']}
        spent = state['spent']
        if {c['for'] for c in costs} != {'reply', 'memories'} or any(abs(sums[w][k] - spent[w][k]) > 1e-9 for w in sums for k in sums[w]) or seen['costs']['main'] != spent \
                or any(c['used']['input'] <= 0 or c['used']['cached'] <= 0 or c['used']['output'] <= 0 for c in costs) or costs[-1]['total'] != {w: spent[w] for w in ('reply', 'memories')}:
            raise SystemExit(f'main used {spent}, its log {sums} in {len(costs)} records, the page last heard {seen["costs"].get("main")}')
        listed = call(port, '/api/s/main/messages?from=0')              # folds: before replies, as streamed, each the same messages in fewer tokens
        folds, layers = [m['fold'] for m in listed if 'fold' in m], [call(port, f'/api/s/main/layer/{n}?from=0') for n in range(len(state['layers']))]
        told = [m['id'] for m in listed if m['participant'] == 'context']
        if len(told) != 1:                                              # its settings never changed, whatever folded
            raise SystemExit(f'main, whose settings never changed, has context messages {told} through {len(folds)} folds')
        reach = lambda nodes: (min(layers[l][p]['first'] for l, p in nodes), max(layers[l][p]['last'] for l, p in nodes))
        if not folds or {m['id']: m['fold'] for m in listed if 'fold' in m} != seen['folds']['main'] or any(m['participant'] != 'assistant' for m in listed if 'fold' in m) or any(reach(f['from']) != reach(f['into']) for f in folds) \
                or any(f['saved'] <= 0 for f in folds) or {c['message'] for c in costs if c['for'] == 'reply'} - {m['id'] for m in listed if m['participant'] == 'assistant'}:
            raise SystemExit(f'main folded {len(folds)} times ({folds[:2]}); the page heard {len(seen["folds"].get("main", []))}')
        start = [m['id'] for m in listed if 'fold' in m][1]                # a view starting at a reply with a fold still shows it
        if [m.get('fold') for m in call(port, f'/api/s/main/messages?from={start}')] != [m.get('fold') for m in listed if m['id'] >= start]:
            raise SystemExit(f'the messages from {start} show other folds than all of them do')
        if state['prompt'] != next(c['used']['input'] for c in reversed(costs) if c['for'] == 'reply') or state['prompt'] != seen['prompts']['main']:
            raise SystemExit(f'main\'s last prompt {state["prompt"]}, the page last heard {seen["prompts"].get("main")}')
        if seen['problems']:
            raise SystemExit(f'the API would reject a request: {seen["problems"][0]}')
        if not seen['thought']:
            raise SystemExit('no reply streamed its reasoning')
        if not seen['forming']:
            raise SystemExit('the page never saw memories forming')
        if not seen.get('contexted', [False])[0]:                       # the model meets its context message; a memory carries it on
            raise SystemExit('the first chat request showed no context message')
        heard = seen.get('memories heard', {}).get('main', [])
        if why := misreported(heard, layers):
            raise SystemExit(why)
        if not any(m['stage'] == 'generating' and m['level'] >= 2 for m in heard):
            raise SystemExit(f'main\'s pages heard no merge written in {len(heard)} updates: {sorted({(m["level"], m["stage"]) for m in heard})}')
        levels = {level for level, _ in state['frontier'] or []}
        if len(state['layers']) < 3 or not levels - {0}:
            raise SystemExit(f'memories did not form or show: layers {state["layers"]}, frontier {state["frontier"]}')
        if why := misgrouped(state, layers):
            raise SystemExit(why)
        call(port, '/api/s/main/settings', {'system': 'You are being tested.'})
        say(port, 'main', 'echo after the folds')
        changed = [words(m) for m in call(port, '/api/s/main/messages') if m['participant'] == 'context'][-1]
        if not changed.startswith(CHANGES_SAY) or changed.split('\n\n')[1:] != ['The user has changed your system prompt. It now reads:', 'You are being tested.']:
            raise SystemExit(f'a setting changed after folding gave more than the change: {changed!r}')
        if (made := call(port, '/api/s/main/fork', {'at': 20, 'name': 'branch'})).get('messages') != 21:   # the fork as the page then shows it
            raise SystemExit(f'the fork answered {str(made)[:80]}, not its state with 21 messages')
        logged = lambda name, query: call(port, f'/api/s/{name}/messages?{query}')
        unfolded = lambda ms: [{k: v for k, v in m.items() if k != 'fold'} for m in ms]   # a fork's page shows only its own folds (ISSUES.md)
        parent, fork = unfolded(logged('main', 'from=0&to=21')), unfolded(logged('branch', 'from=0'))
        if fork != parent:
            raise SystemExit('the fork does not share its parent\'s messages')
        if call(port, '/api/s/branch')['settings'] != call(port, '/api/s/main')['settings']:
            raise SystemExit('the fork\'s settings are not its parent\'s')
        forked = chat(port, 'branch', turns // 3, turns)
        if seen['problems']:
            raise SystemExit(f'the API would reject a request: {seen["problems"][0]}')
        for headers in ({'Host': 'evil.example:80', 'x-connectome': '1'}, {}):     # another site's page, by DNS or by form
            request = urllib.request.Request(f'http://127.0.0.1:{port}/api/settings', data=b'{"base": "http://evil.example"}', headers=headers)
            try:
                urllib.request.urlopen(request, timeout=10)
                raise SystemExit(f'the app took settings from another site ({headers})')
            except urllib.error.HTTPError as error:
                if error.code != 403:
                    raise
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/libs.js', timeout=10) as r:        # the page's markdown, and what cleans it
            if b'marked v16' not in (libs := r.read()) or b'DOMPurify' not in libs or b'katex' not in libs:
                raise SystemExit('the app does not serve the page its libraries')
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/katex.css', timeout=10) as css, urllib.request.urlopen(f'http://127.0.0.1:{port}/fonts/KaTeX_Main-Regular.woff2', timeout=10) as font:
            if b'KaTeX_Main' not in css.read() or font.read(4) != b'wOF2':
                raise SystemExit('the app does not serve the math its stylesheet and fonts')
        call(port, '/api/settings', {'name': 'plain', 'key': 'k-123', 'base': f'http://127.0.0.1:{plain_port}/v1'})   # a base with /v1, as OpenRouter's
        call(port, '/api/s/branch/settings', {'provider': 'plain', 'model': 'mock-2'})
        before = call(port, '/api/s/branch')['spent']
        say(port, 'branch', 'with the saved key, over plain HTTP')
        after = settle(port, 'branch')['spent']                          # mock-2's provider reports no cost, but tokens
        if after['total']['cost'] != before['total']['cost'] or after['total']['input'] <= before['total']['input']:
            raise SystemExit(f'a turn whose provider reports no cost: {before} then {after}')
        try:
            say(port, 'branch', 'refuse once, then go on')
            raise SystemExit('a turn whose request failed went through')
        except SystemExit as failed:
            if 'Refused' not in str(failed):
                raise
        say(port, 'branch', None)
        learnt = [json.loads(line)['multiplier'] for line in Path(root, 'branch', 'compiles.jsonl').read_text().splitlines()][-3:]
        if (learnt[0] == learnt[1] and learnt[1] != 0.6) or learnt[1] != learnt[2]:   # the failed request's compile learnt from the reply before it (unless at its floor, 0.6), and nothing since has
            raise SystemExit(f'around a failed request the price multiplier went {learnt}')
        shown, mode = call(port, '/api/settings')['providers'], os.stat(os.path.join(root, 'settings.json')).st_mode & 0o777
        listed = next((p for p in shown if p['name'] == 'plain'), None)
        kept, own = Path(root, 'settings.json').read_text(), Path(root, 'branch', 'session_settings.json').read_text()
        if (seen['key'], seen['model']) != ('k-123', 'mock-2') or listed != {'name': 'plain', 'base': f'http://127.0.0.1:{plain_port}/v1', 'key': True, 'models': []} \
                or 'k-123' in json.dumps(shown) + own or 'k-123' not in kept or mode != 0o600:
            raise SystemExit(f'settings: the API saw key {seen["key"]!r} and model {seen["model"]!r}, the page sees {shown}, settings.json has mode {mode:o}')
        call(port, '/api/settings', {'name': 'plain', 'models': [' mock-2', 'mock-3', 'mock-2', '']})   # each once, trimmed, blanks left out
        if not (resaved := next(p for p in call(port, '/api/settings', {'name': 'plain', 'base': f'http://127.0.0.1:{plain_port}/v1', 'key': ' '})['providers'] if p['name'] == 'plain'))['key'] \
                or resaved['models'] != ['mock-2', 'mock-3']:
            raise SystemExit(f'a provider saved without a key or models lost them: {resaved}')
        everything = json.loads(Path(root, 'settings.json').read_text())
        del everything['providers']['plain']['models']                  # a provider written by hand lists none
        Path(root, 'settings.json').write_text(json.dumps(everything))
        try:
            call(port, '/api/settings', {'name': 'plain', 'models': 'mock-2'})
            raise SystemExit('a provider took models that are not a list')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        if next(p for p in call(port, '/api/settings')['providers'] if p['name'] == 'plain')['models'] != []:
            raise SystemExit('a provider without models in settings.json lists some')
        call(port, '/api/settings', {'name': 'spare', 'base': 'https://spare.example'})
        if 'spare' in [p['name'] for p in call(port, '/api/settings', {'name': 'spare', 'delete': True})['providers']]:
            raise SystemExit('a provider deleted is still there')
        for wrong in [{'name': 'spare', 'delete': True}, {'name': 'default', 'delete': True}]:   # one there isn't, and one a preset is on
            try:
                call(port, '/api/settings', wrong)
                raise SystemExit(f'the settings took {wrong}')
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
        presetted(port, root, ca)
        drafted(port, root)
        transcribed(port, root, f'https://localhost:{mock_port}')
        secured(ca)
        foldered(port)
        Path(root, 'old').mkdir()                                       # a session without settings has none to run with
        if 'session_settings.json' not in (call(port, '/api/s/old')['problem'] or '') or call(port, '/api/s/old/messages') != []:
            raise SystemExit('a session without settings did not say so, or show its log')
        try:
            call(port, '/api/s/old/say', {'text': 'hello'})
            raise SystemExit('a session without settings took a message')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        own = json.loads(Path(root, 'branch', 'session_settings.json').read_text())
        Path(root, 'branch', 'session_settings.json').write_text(json.dumps({**own, 'provider': 'gone'}))    # its provider removed by hand
        if (lost := call(port, '/api/s/branch'))['settings'] != {**own, 'provider': 'gone'} or 'gone' not in (lost['problem'] or '') \
                or call(port, '/api/s/branch/settings', {'provider': 'plain'})['problem']:
            raise SystemExit(f'a session whose provider has gone shows {lost["settings"]}, {lost["problem"]}')
        for path, wrong in [('settings', {'provider': 'nowhere'}), ('settings', {'workspace': '/nonexistent/dir'}), ('settings', {'config': {'merge_threshold': 3}}),
                            ('fork', {'at': 5, 'name': 'branch'}), ('approve', {'id': 'call-none', 'answer': 'allow'})]:   # a fork onto a session there is, an answer no call waits for
            try:
                call(port, f'/api/s/main/{path}', wrong)
                raise SystemExit(f'a session took the {path} {wrong}')
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
        call(port, '/api/sessions', {'name': 'shell', 'workspace': tempfile.mkdtemp()})
        say(port, 'shell', 'call ' + json.dumps([['bash', {'command': 'echo hi'}]]))
        call(port, '/api/s/shell/settings', {'workspace': None})
        asked = len(seen['asked'])
        say(port, 'shell', 'call ' + json.dumps([['bash', {'command': 'echo again'}]]))
        if 'no workspace' not in (lost := seen['results'][-1][0]).get('content', '') or not lost.get('is_error') or seen['problems'] or seen['asked'][asked:]:
            raise SystemExit(f'bash after the workspace went: {lost}, asked {seen["asked"]}, problems {seen["problems"][:1]}')
        call(port, '/api/sessions', {'name': 'story'})
        try:
            call(port, '/api/s/story/continue', {})
            raise SystemExit('a session without messages continued')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        say(port, 'story', 'tell me a long story')
        say(port, 'story', None)                                        # the reply was cut short: it goes on
        try:
            say(port, 'story', 'refuse once please')
            raise SystemExit('a turn whose request failed went through')
        except SystemExit as failed:
            if 'Refused' not in str(failed) or 'tried' in str(failed):
                raise
        say(port, 'story', None)                                        # the request failed: the message gets its answer
        call(port, '/api/sessions', {'name': 'unpriced'})                # a model whose provider reports no cost: tokens, but no cost
        call(port, '/api/s/unpriced/settings', {'model': 'mock-2'})
        say(port, 'unpriced', 'hello')
        if (spent := settle(port, 'unpriced')['spent']['total'])['cost'] is not None or spent['input'] <= 0:
            raise SystemExit(f'a session no provider priced has used {spent}')
        costs = Path(root, 'unpriced', 'costs.jsonl')                    # a record edited into one the app can't read is passed over
        costs.write_text(costs.read_text() + json.dumps({'id': len(costs.read_text().splitlines()), 'for': 'lunch'}, separators=(',', ':')) + '\n')
        if (edited := call(port, '/api/s/unpriced'))['spent']['total'] != spent or edited['prompt'] is None:
            raise SystemExit(f'after a hand edit to its costs the session shows {edited["spent"]}, its prompt {edited["prompt"]}')
        call(port, '/api/sessions', {'name': 'tight'})                   # a message bigger than the window leaves the context
        call(port, '/api/s/tight/settings', {'window': 3000, 'reserve': 1000, 'fold_above': 2000, 'fold_to': 1800})   # the band the window gives
        try:
            say(port, 'tight', 'too long ' * 2000)
            raise SystemExit('a context that does not fit was sent')
        except SystemExit as refused:
            took, told = re.search(r'it takes (\d+) tokens', str(refused)), re.search(r'It holds 0 memories \(0 tokens\), 0 chunks raw that have no memory yet \(0\), (\d+) tokens of messages not yet in a chunk .* and the 0 most recent', str(refused))
            if "The context doesn't fit" not in str(refused) or 'less 1000 for the reply' not in str(refused) or 'Raise the window' not in str(refused) \
                    or not took or not told or took[1] != told[1]:   # all of it the message: past the recent window, the tail has none, and alone it closes no chunk
                raise
        call(port, '/api/sessions', {'name': 'cut'})                     # a reply whose stream is cut off: kept; then one whose request fails: tried again
        before, started = len(seen['retries']), time.monotonic()
        try:
            say(port, 'cut', 'cut off once')
            raise SystemExit('a reply whose stream was cut off went on as whole')
        except SystemExit as cut:
            if 'ended before the reply did; the reply is kept as far as it came' not in str(cut):
                raise
        say(port, 'cut', 'fail once, then answer')
        retries, logged = seen['retries'][before:], call(port, '/api/s/cut/messages')
        if [(r['n'], r['of']) for r in retries] != [(1, 5)] or 'Overloaded' not in retries[0]['why'] \
                or [m['participant'] for m in logged] != ['context', 'user', 'assistant', 'user', 'assistant'] or not all(words(m).startswith('Reply ') for m in logged[2::2]) or time.monotonic() - started < 0.5:
            raise SystemExit(f'cut off, then tried again: the page heard {retries}, the log holds {[(m["participant"], words(m)[:20]) for m in logged]}')
        call(port, '/api/sessions', {'name': 'mended'})
        say(port, 'mended', 'a first message')
        log = Path(root, 'mended', 'messages.jsonl')
        kept = log.read_bytes()
        log.write_bytes(kept + b'not a record\n')                      # a hand edit the library can't read
        try:
            say(port, 'mended', 'after a bad edit')
            raise SystemExit('a turn on a log the library can\'t read went through')
        except SystemExit as failed:
            if 'failed' not in str(failed):
                raise
        log.write_bytes(kept)                                           # mended, the session's thread goes on
        say(port, 'mended', 'after the mend')
        told = [(m['participant'], words(m)[:16]) for m in call(port, '/api/s/story/messages') if m['participant'] != 'context']
        if told[:4] != [('user', 'tell me a long s'), ('assistant', 'Once upon a time'), ('assistant', ' and so the stor'), ('user', 'refuse once plea')] \
                or told[4:] != [('assistant', told[4][1])] or not told[4][1].startswith('Reply') or seen['prefills'] != 1:
            raise SystemExit(f'continuing: the log holds {told}, {seen["prefills"]} requests went on from a reply')
        circled(port, root)
        call(port, '/api/s/branch/settings', {'provider': 'default'})
        call(port, '/api/settings', {'name': 'default', 'base': f'https://127.0.0.1:{mock_port}'})
        try:
            say(port, 'branch', 'to a name the certificate does not hold')
            raise SystemExit('the app talked to a server whose certificate names another host')
        except SystemExit as refused:
            if 'certificate' not in str(refused).lower():
                raise
        call(port, '/api/settings', {'name': 'default', 'base': f'https://localhost:{mock_port}'})
        settle(port, 'branch')
        _, _, times = say(port, 'branch', 'answer slowly please')
        if len(times) < 5 or times[-1] - times[0] < 0.75:
            raise SystemExit(f'the reply reached the page all at once: {len(times)} pieces over {times[-1] - times[0]:.2f} s')
        settle(port, 'branch')
        before = call(port, '/api/s/branch')['messages']   # a fork is made at once, while its session's turn runs, not after it
        call(port, '/api/s/branch/say', {'text': 'answer slowly once more'})
        for _ in range(100):
            if call(port, '/api/s/branch')['running']: break
            time.sleep(0.02)
        started = time.time()
        twig = call(port, '/api/s/branch/fork', {'at': before - 1, 'name': 'twig'})
        if time.time() - started > 0.5 or twig['messages'] != before or not call(port, '/api/s/branch')['running']:
            raise SystemExit(f'a fork during a turn took {time.time() - started:.2f} s, made {twig["messages"]} messages of {before}, the turn running: {call(port, "/api/s/branch")["running"]}')
        settle(port, 'branch')
        exported = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/s/branch/export', timeout=60).read()   # the fork as one file, its parent's share with it (export.rs)
        imported = lambda data, name: urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/api/import?name={name}', data=data, headers={'x-connectome': '1'}), timeout=60)
        carried = json.loads(imported(exported, 'carried').read())['name']
        again = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/s/carried/export', timeout=60).read()
        shown = lambda name: {k: call(port, f'/api/s/{name}')[k] for k in ('messages', 'layers', 'frontier')}
        if carried != 'carried' or again.split(b'\n')[1:] != exported.split(b'\n')[1:] or shown('carried') != shown('branch') \
                or call(port, '/api/s/carried/messages?from=0') != call(port, '/api/s/branch/messages?from=0') or Path(root, 'carried', 'fork.json').exists():
            raise SystemExit(f'the imported fork is {carried}: {shown("carried")}, not {shown("branch")}, or its logs changed on the way')
        try:
            imported(exported[:len(exported) * 2 // 3], 'halfway')
            raise SystemExit('a session file cut short was imported')
        except urllib.error.HTTPError as refused:
            if 'cut short' not in json.loads(refused.read())['error'] or [d for d in os.listdir(root) if d.startswith(('halfway', '.import'))]:
                raise SystemExit(f'a session file cut short was refused so: {os.listdir(root)}')
        if 'unseen' not in seen['statuses'] or 'failed' not in seen['statuses']:   # its sessions, made through the page, are seen as made: a turn of theirs shows
            raise SystemExit(f'the sidebar showed no turn done or failed unseen: {seen["statuses"]}')
        return (f'main: {state["messages"]} messages, layers {state["layers"]}, context {state["armed"]:.0f}/{WINDOW} tokens, multiplier {state["multiplier"]:.3f}; '
                f'branch: {forked["messages"]} messages, layers {forked["layers"]}; app peak memory {peak_kb(app.pid)} KB')
    finally:
        app.terminate()
        mock.shutdown()
        plain.shutdown()


def channeled(tls, ca) -> str:
    """Channels: one made through the API (a name taken, or not a name, refused) and sessions put in
    it, two with inputs on and one without. A post, the user's or one a session makes with
    message_channel, goes at once to each session there with inputs on but the one that posted it,
    headed by the channel and who posted it and ending with how to reply there, then the channel's
    description once it has one, and an idle session takes a turn on it; the call's result names who
    heard it, and, under a limit of posts a day, how many the session has left, a post past it refused
    (0 or less: no limit). A page following the channel gets each
    post once, as it's logged. Posting in a channel the session isn't in fails; joining or posting to a
    channel there isn't is refused, leaving takes a session out, the sessions listed leave out the
    channels' directory, and a fork is in no channel."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
    log = lambda name: [(m['participant'], words(m)) for m in call(port, f'/api/s/{name}/messages') if m['participant'] != 'context']   # context messages aside
    results = lambda name, since=0: [(b['content'], b.get('isError', False)) for m in call(port, f'/api/s/{name}/messages')[since:] for b in m['content'] if b['type'] == 'tool_result']
    posts = lambda: [(p['from'], p['text']) for p in call(port, '/api/c/lounge/posts')]
    members = lambda: {m['name']: m['inputs'] for c in call(port, '/api/channels') if c['name'] == 'lounge' for m in c['members']}
    heard = lambda who, text, about='': f'{who} posted in #lounge:\n\n{text}\n\n(To reply in #lounge, use message_channel with channel "lounge"; what you say otherwise stays in your session.)' \
        + (f'\n\nAbout #lounge: {about}' if about else '')
    described = lambda: next(c for c in call(port, '/api/channels') if c['name'] == 'lounge').get('description')
    post = lambda text: 'call ' + json.dumps([['message_channel', {'channel': 'lounge', 'text': text}]])

    def refused(path, body):
        try:
            call(port, path, body)
            raise SystemExit(f'{path} took {body}')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
    try:
        if [c['name'] for c in call(port, '/api/channels', {'name': 'lounge'})] != ['lounge']:
            raise SystemExit(f'the channels listed as {call(port, "/api/channels")}')
        refused('/api/channels', {'name': 'lounge'})
        refused('/api/channels', {'name': 'no good'})
        for name in ('ann', 'bob', 'cy'):
            call(port, '/api/sessions', {'name': name})
        call(port, '/api/s/ann/channel', {'channel': 'lounge', 'inputs': True})
        call(port, '/api/s/bob/channel', {'channel': 'lounge', 'inputs': True})
        if call(port, '/api/s/cy/channel', {'channel': 'lounge'})['settings'].get('channels') != {'lounge': {'inputs': False}} \
                or members() != {'ann': True, 'bob': True, 'cy': False}:
            raise SystemExit(f'joined, the channel has {members()}')
        page = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/c/lounge/stream', timeout=10)
        call(port, '/api/c/lounge/post', {'text': post('echo hi all')})   # ann and bob each post it, and each hears the other's
        calm(port, 'ann', 'bob', 'cy')
        if posts()[0] != (None, post('echo hi all')) or sorted(posts()[1:]) != [('ann', 'echo hi all'), ('bob', 'echo hi all')] or log('cy'):
            raise SystemExit(f'the channel has {posts()}, cy heard {log("cy")}')
        for me, other in (('ann', 'bob'), ('bob', 'ann')):
            got = [text for who, text in log(me) if who == '#lounge']
            if sorted(got) != sorted([heard('The user', post('echo hi all')), heard(other, 'echo hi all')]) or log(me)[-1] != ('assistant', 'hi all') \
                    or results(me) != [(f'Posted in #lounge; {other} heard it.', False)]:
                raise SystemExit(f'{me} heard {log(me)}, its call got {results(me)}')
        streamed = []
        while len(streamed) < 3:
            if (line := page.readline()).strip():
                streamed.append(json.loads(line)['post'])
        page.close()
        if [p['id'] for p in streamed] != [0, 1, 2] or [(p['from'], p['text']) for p in streamed] != posts():
            raise SystemExit(f'a page following the channel got {streamed}')
        about = 'Post only when it matters.'
        if [c.get('description') for c in call(port, '/api/c/lounge/describe', {'description': f'  {about}\n'})] != [about] or described() != about:
            raise SystemExit(f'the channel described as {described()!r}')
        counts = len(log('ann')), len(log('bob'))                      # cy, without inputs, posts all the same
        say(port, 'cy', post('echo from cy'))
        calm(port, 'ann', 'bob', 'cy')
        if posts()[-1] != ('cy', 'echo from cy') or results('cy') != [('Posted in #lounge; ann and bob heard it.', False)] \
                or log('ann')[counts[0]:] != [('#lounge', heard('cy', 'echo from cy', about)), ('assistant', 'from cy')] \
                or log('bob')[counts[1]:] != [('#lounge', heard('cy', 'echo from cy', about)), ('assistant', 'from cy')]:
            raise SystemExit(f'cy posted {posts()[-1]}, its call got {results("cy")}, ann heard {log("ann")[counts[0]:]}')
        call(port, '/api/c/lounge/describe', {'description': ' '})
        if described() is not None:
            raise SystemExit(f'a blank description left {described()!r}')
        count = len(call(port, '/api/s/cy/messages'))
        say(port, 'cy', 'call ' + json.dumps([['message_channel', {'channel': 'elsewhere', 'text': 'hi'}]]))
        if results('cy', count) != [("you're not in #elsewhere", True)] or len(posts()) != 4:
            raise SystemExit(f'a post in a channel cy isn\'t in got {results("cy", count)}')
        call(port, '/api/s/cy/channel', {'channel': 'lounge', 'per_day': 2})   # cy, which has posted once, may post twice a day: once more, then no more
        if {m['name']: m['per_day'] for c in call(port, '/api/channels') if c['name'] == 'lounge' for m in c['members']} != {'ann': None, 'bob': None, 'cy': 2}:
            raise SystemExit(f'the channel lists {call(port, "/api/channels")}')
        count = len(call(port, '/api/s/cy/messages'))
        say(port, 'cy', post('echo two'))
        say(port, 'cy', post('echo three'))
        calm(port, 'ann', 'bob', 'cy')
        limited = results('cy', count)
        if limited[0] != ('Posted in #lounge; ann and bob heard it. You have 0 of your 2 posts a day left there.', False) or not limited[1][1] \
                or not re.fullmatch(r"Rate limit exceeded: you've posted 2 times in #lounge in the last 24 hours, the most the user allows there; your next post can go in (23 h 59|24 h 0) min\.", limited[1][0]) \
                or posts()[-1] != ('cy', 'echo two'):
            raise SystemExit(f'cy, two posts a day, got {limited}, and the channel ends {posts()[-1]}')
        for unlimited in (0, -1):                                       # 0 or less: no limit
            call(port, '/api/s/cy/channel', {'channel': 'lounge', 'per_day': unlimited})
            count = len(call(port, '/api/s/cy/messages'))
            say(port, 'cy', post(f'echo free {unlimited}'))
            calm(port, 'ann', 'bob', 'cy')
            if results('cy', count) != [('Posted in #lounge; ann and bob heard it.', False)] or call(port, '/api/s/cy')['settings']['channels'] != {'lounge': {'inputs': False}}:
                raise SystemExit(f'cy, {unlimited} posts a day, got {results("cy", count)}')
        refused('/api/s/ann/channel', {'channel': 'nowhere', 'inputs': True})
        refused('/api/c/nowhere/post', {'text': 'hi'})
        refused('/api/c/nowhere/describe', {'description': 'hi'})
        refused('/api/c/lounge/post', {'text': '  '})
        call(port, '/api/s/bob/channel', {'channel': 'lounge', 'leave': True})
        call(port, '/api/s/ann/fork', {'at': 0, 'name': 'ann-fork'})
        if members() != {'ann': True, 'cy': False} or call(port, '/api/s/ann-fork')['settings'].get('channels') \
                or sorted(s['name'] for s in call(port, '/api/sessions')) != ['ann', 'ann-fork', 'bob', 'cy']:
            raise SystemExit(f'the channel has {members()}, the fork {call(port, "/api/s/ann-fork")["settings"].get("channels")}, the sessions {call(port, "/api/sessions")}')
        return f'a channel of {len(posts())} posts among three sessions, which ann and bob heard in {len(log("ann"))} and {len(log("bob"))} messages'
    finally:
        app.terminate()
        mock.shutdown()

def boarded(tls, ca) -> str:
    """Boards: one made through the API (a name taken, or not a name, refused), with sessions put on it:
    ones with a workspace, not one without or a companion. A session on it has its system prompt say
    where it is, and reaches its folder, bound into the sandbox (which can't write the rest of /tmp
    here), with bash and edit. A task handed to a session tells it, as a message ending with how boards
    work and then the board's description, unless it took the task itself, and a comment tells the
    task's owner, unless they wrote it; changes from the page are the user's. Columns are added and taken
    out (an empty one, not done), and a task moved and deleted; a fork is on no board."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
    everything = json.loads(Path(root, 'settings.json').read_text())
    everything['sandbox']['rw'] = []                                   # /tmp, where root and the board are, out of reach but for the binding
    Path(root, 'settings.json').write_text(json.dumps(everything))
    folder = Path(root, '.boards', 'sprint')
    log = lambda name: [(m['participant'], words(m)) for m in call(port, f'/api/s/{name}/messages') if m['participant'] != 'context']   # context messages aside
    notes = lambda name: [text for who, text in log(name) if who == 'board:sprint']
    results = lambda name, since: [(b['content'], b.get('isError', False)) for m in call(port, f'/api/s/{name}/messages')[since:] for b in m['content'] if b['type'] == 'tool_result']
    view = lambda: call(port, '/api/b/sprint')
    change = lambda body: call(port, '/api/b/sprint/change', body)
    reminder = lambda me, about='': f'(Board sprint is the folder {folder}: a folder per column, and a .md file per task, its owner in its front matter and comments appended to it as lines "- **{me}**: …".)' \
        + (f'\nAbout sprint: {about}' if about else '')
    bash = lambda command: 'call ' + json.dumps([['bash', {'command': command}]])

    def refused(path, body):
        try:
            call(port, path, body)
            raise SystemExit(f'{path} took {body}')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
    try:
        if call(port, '/api/boards', {'name': 'sprint'}) != [{'name': 'sprint', 'open': 0, 'members': 0}]:
            raise SystemExit(f'the boards listed as {call(port, "/api/boards")}')
        refused('/api/boards', {'name': 'sprint'})
        refused('/api/boards', {'name': 'no good'})
        for name in ('ann', 'bob', 'pal'):
            call(port, '/api/sessions', {'name': name, 'workspace': tempfile.mkdtemp()})
        call(port, '/api/sessions', {'name': 'lone'})
        call(port, '/api/s/pal/settings', {'accompanies': 'ann'})       # a companion, as its settings say
        for name in ('ann', 'bob'):
            call(port, f'/api/s/{name}/settings', {'allow': ['bash', 'edit']})
            call(port, f'/api/s/{name}/board', {'board': 'sprint'})
        refused('/api/s/lone/board', {'board': 'sprint'})
        refused('/api/s/pal/board', {'board': 'sprint'})
        refused('/api/s/ann/board', {'board': 'nowhere'})
        if view()['members'] != ['ann', 'bob'] or [c['name'] for c in view()['columns']] != ['todo', 'doing', 'done']:
            raise SystemExit(f'the board has {view()}')
        task = f'{folder}/todo/1-count-the-bees.md'                    # ann makes a task for bob with bash, in the sandbox
        say(port, 'ann', bash(f"printf -- '---\\ntitle: Count the bees\\nowner: bob\\n---\\nAll of them.\\n\\n## Comments\\n' > {task}"))
        calm(port, 'ann', 'bob')
        said = [words(m) for m in call(port, '/api/s/ann/messages') if m['participant'] == 'context']
        if not any(f'You\'re on the kanban board sprint (at {folder})' in text and '"- **ann**: …"' in text for text in said) or any('kanban' in system for system, _ in seen['requests']):
            raise SystemExit(f'ann\'s context messages said {said}; a system prompt told of a board')
        handed = f'On board sprint, ann handed you the new task "Count the bees" (todo/1-count-the-bees.md).\n\n{reminder("bob")}'
        if notes('bob') != [handed] or notes('ann'):
            raise SystemExit(f'bob was told {notes("bob")}, ann {notes("ann")}; the board has {view()}')
        counts = len(log('ann')), len(call(port, '/api/s/ann/messages'))   # ann takes a task itself, and edits bob's task: no word to either
        say(port, 'ann', bash(f"printf -- '---\\ntitle: Sweep up\\nowner: ann\\n---\\n' > {folder}/todo/2-sweep-up.md"))
        say(port, 'ann', 'call ' + json.dumps([['edit', {'path': task, 'old': 'All of them.', 'new': 'All of them, twice.'}]]))
        calm(port, 'ann', 'bob')
        if results('ann', counts[1]) != [('\n[exit code 0]', False), (f'edited {task} at line 5', False)] or notes('ann') or len(notes('bob')) != 1:
            raise SystemExit(f'ann\'s calls got {results("ann", counts[1])}; ann was told {notes("ann")}, bob {notes("bob")[1:]}')
        about = 'Count carefully.'
        call(port, '/api/b/sprint/describe', {'description': about})
        say(port, 'ann', bash(f"printf -- '- **ann**: how many so far?\\n' >> {task}"))     # ann comments on bob's task, bob on it too
        say(port, 'bob', bash(f"printf -- '- **bob**: seven\\n' >> {task}"))
        calm(port, 'ann', 'bob')
        asked = f'On board sprint, ann commented on your task "Count the bees" (todo/1-count-the-bees.md):\n\nhow many so far?\n\n{reminder("bob", about)}'
        if notes('bob')[1:] != [asked] or notes('ann'):
            raise SystemExit(f'after the comments bob was told {notes("bob")[1:]}, ann {notes("ann")}')
        change({'op': 'update', 'file': '1-count-the-bees.md', 'column': 'doing'})   # the user's: a move tells no one, a comment and a hand-over do
        change({'op': 'comment', 'file': '1-count-the-bees.md', 'text': 'thanks!'})
        change({'op': 'update', 'file': '1-count-the-bees.md', 'owner': 'ann'})
        calm(port, 'ann', 'bob')
        thanked = f'On board sprint, the user commented on your task "Count the bees" (doing/1-count-the-bees.md):\n\nthanks!\n\n{reminder("bob", about)}'
        given = f'On board sprint, the user handed you the task "Count the bees" (doing/1-count-the-bees.md).\n\n{reminder("ann", about)}'
        if notes('bob')[2:] != [thanked] or notes('ann') != [given]:
            raise SystemExit(f'after the user\'s changes bob was told {notes("bob")[2:]}, ann {notes("ann")}')
        got = call(port, '/api/b/sprint/t/1-count-the-bees.md')
        if (got['column'], got['owner'], got['description'], [(c['who'], c['text']) for c in got['comments']]) != ('doing', 'ann', 'All of them, twice.', [('ann', 'how many so far?'), ('bob', 'seven'), ('user', 'thanks!')]):
            raise SystemExit(f'the task reads {got}')
        change({'op': 'make', 'column': 'todo', 'title': 'Write it up'})
        change({'op': 'column', 'add': 'review'})
        if [(c['name'], [t['file'] for t in c['tasks']]) for c in view()['columns']] != [('todo', ['2-sweep-up.md', '3-write-it-up.md']), ('doing', ['1-count-the-bees.md']), ('review', []), ('done', [])]:
            raise SystemExit(f'the board has {view()["columns"]}')
        for wrong in ({'op': 'column', 'remove': 'done'}, {'op': 'column', 'remove': 'todo'}, {'op': 'column', 'add': 'no good'}, {'op': 'make', 'column': 'nowhere', 'title': 't'},
                      {'op': 'update', 'file': 'nothing.md', 'column': 'done'}):
            refused('/api/b/sprint/change', wrong)
        change({'op': 'column', 'order': ['review', 'todo', 'doing']})   # columns put in order, done last whatever
        if [c['name'] for c in view()['columns']] != ['review', 'todo', 'doing', 'done']:
            raise SystemExit(f'put in order, the board has {[c["name"] for c in view()["columns"]]}')
        for wrong in ({'op': 'column', 'order': ['todo', 'doing']}, {'op': 'column', 'order': ['review', 'todo', 'doing', 'done']}, {'op': 'column', 'order': ['todo', 'todo', 'doing', 'review']}):
            refused('/api/b/sprint/change', wrong)
        change({'op': 'column', 'order': ['todo', 'doing', 'review']})
        change({'op': 'column', 'remove': 'review'})
        change({'op': 'delete', 'file': '3-write-it-up.md'})
        if [c['name'] for c in view()['columns']] != ['todo', 'doing', 'done'] or call(port, '/api/boards') != [{'name': 'sprint', 'open': 2, 'members': 2}]:
            raise SystemExit(f'the board has {view()["columns"]}, the boards {call(port, "/api/boards")}')
        call(port, '/api/s/bob/board', {'board': 'sprint', 'leave': True})
        call(port, '/api/s/ann/fork', {'at': 0, 'name': 'ann-fork'})
        if view()['members'] != ['ann'] or call(port, '/api/s/ann-fork')['settings'].get('boards') \
                or sorted(s['name'] for s in call(port, '/api/sessions')) != ['ann', 'ann-fork', 'bob', 'lone', 'pal']:
            raise SystemExit(f'the board has {view()["members"]}, the fork {call(port, "/api/s/ann-fork")["settings"].get("boards")}')
        return f'a board of {sum(len(c["tasks"]) for c in view()["columns"])} tasks, bob told of it {len(notes("bob"))} times and ann {len(notes("ann"))}'
    finally:
        app.terminate()
        mock.shutdown()


forwarded = []   # what the gateway's upstream got: (method, path, headers, body)
streamed, held = threading.Event(), []   # set once the gateway's client has the first event; whether the upstream waited in vain
EVENTS = ['event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"h\u00e9"}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n']


class Upstream(BaseHTTPRequestHandler):
    """What the gateway forwards to: it keeps each request as it came (forwarded) and answers
    /v1/messages with EVENTS, chunked, the rest only once the client has the first (or after 5 s,
    which held notes); a model of 'refused' with a 401, as the API answers a bad key, and one of
    'vanish' not at all, the connection closed; and a GET with a list of models."""
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def keep(self, body):
        forwarded.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body))

    def do_GET(self):
        self.keep(b'')
        self.whole(200, json.dumps({'data': [{'id': 'claude-test'}]}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers['content-length']))
        self.keep(body)
        if json.loads(body)['model'] == 'vanish':
            self.close_connection = True
            return
        if json.loads(body)['model'] == 'refused':
            return self.whole(401, json.dumps({'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}).encode())
        self.send_response(200)
        for name, value in (('content-type', 'text/event-stream'), ('request-id', 'req_1'), ('transfer-encoding', 'chunked')):
            self.send_header(name, value)
        self.end_headers()
        for i, event in enumerate(EVENTS):
            data = event.encode()
            self.wfile.write(b'%x\r\n%s\r\n' % (len(data), data))
            self.wfile.flush()
            if i == 0:
                held.append(not streamed.wait(5))
        self.wfile.write(b'0\r\n\r\n')

    def whole(self, code, body):
        self.send_response(code)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def gatewayed(tls, ca) -> str:
    """The gateway, to an upstream over TLS (--upstream, trusted through --ca): a request goes on with
    its body byte for byte and its headers, credentials and the session's id among them, but this
    connection's (host, x-connectome, accept-encoding); the answer comes back with its status, its
    headers but the connection's, and its body as the upstream sent it, each event as it comes, a 401
    as one; an upstream that never answers is a 502 that says why. Each exchange joins its session's recording, credentials left out; one without a session id,
    or with one that isn't a name, joins 'unnamed'. A POST without x-connectome goes nowhere."""
    import http.client
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls, Upstream)
    app = launch(root, port, ca, '--upstream', f'https://localhost:{mock_port}')

    def through(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        connection.request(method, path, body=body, headers=headers or {})
        return connection.getresponse()

    def recorded(session, count):
        path = Path(root) / '.gateway' / session / 'exchanges.jsonl'
        for _ in range(100):   # the hub writes it once the answer has gone
            if path.exists() and len(lines := path.read_text().splitlines()) >= count:
                return [json.loads(line) for line in lines]
            time.sleep(0.05)
        raise SystemExit(f'{session} recorded {path.read_text() if path.exists() else "nothing"}')
    try:
        body = '{"model": "claude-test",   "stream": true, "messages": [{"role": "user", "content": "h\u00e9 é"}]}'.encode()
        sent = {'authorization': 'Bearer secret-token', 'anthropic-beta': 'oauth-2025-04-20,fine-grained', 'x-claude-code-session-id': 'abc-123',
                'content-type': 'application/json', 'user-agent': 'claude-cli/test', 'accept-encoding': 'gzip, br', 'x-connectome': '1'}
        answer = through('POST', '/gateway/v1/messages?beta=true', body, sent)
        first = answer.readline() + answer.readline() + answer.readline()
        streamed.set()
        rest = answer.read()
        method, path, headers, got = forwarded[0]
        kept = {k: v for k, v in sent.items() if k not in ('accept-encoding', 'x-connectome')}
        if (method, path, got) != ('POST', '/v1/messages?beta=true', body) or any(headers.get(k) != v for k, v in kept.items()) \
                or 'x-connectome' in headers or headers.get('host') != f'localhost:{mock_port}' or 'gzip' in headers.get('accept-encoding', ''):
            raise SystemExit(f'the upstream got {forwarded[0]}')
        if answer.status != 200 or answer.getheader('content-type') != 'text/event-stream' or answer.getheader('request-id') != 'req_1' \
                or answer.getheader('transfer-encoding') or (first + rest).decode() != ''.join(EVENTS) or held != [False]:
            raise SystemExit(f'the client got {answer.status} {answer.getheaders()} {first + rest!r}, the first event held back: {held}')
        refused = through('POST', '/gateway/v1/messages', b'{"model":"refused"}', {'x-api-key': 'secret-key', 'x-claude-code-session-id': 'abc-123', 'x-connectome': '1'})
        if refused.status != 401 or json.loads(refused.read())['error']['type'] != 'authentication_error':
            raise SystemExit(f'a 401 upstream came back as {refused.status}')
        listed = through('GET', '/gateway/v1/models', headers={'x-claude-code-session-id': '../away'})
        if listed.status != 200 or json.loads(listed.read()) != {'data': [{'id': 'claude-test'}]} or forwarded[2][:2] != ('GET', '/v1/models'):
            raise SystemExit(f'a GET came back as {listed.status}, the upstream got {forwarded[2:]}')
        if through('POST', '/gateway/v1/messages', b'{}').status != 403 or len(forwarded) != 3:
            raise SystemExit(f'a POST without x-connectome went on: {forwarded[3:]}')
        gone = through('POST', '/gateway/v1/messages', b'{"model":"vanish"}', {'x-claude-code-session-id': 'abc-123', 'x-connectome': '1'})
        if gone.status != 502 or json.loads(gone.read())['error']['type'] != 'api_error':
            raise SystemExit(f'an upstream that never answered came back as {gone.status}')
        stream, failed, vanished = recorded('abc-123', 3)
        if (stream['method'], stream['path'], stream['body'], stream['status'], stream['answer'], stream['failed']) != ('POST', '/v1/messages?beta=true', json.loads(body), 200, ''.join(EVENTS), None) \
                or stream['headers'].get('authorization') != '(left out)' or stream['headers'].get('anthropic-beta') != sent['anthropic-beta'] \
                or stream['answer_headers'].get('content-type') != 'text/event-stream' or 'x-connectome' in stream['headers']:
            raise SystemExit(f'the stream was recorded as {stream}')
        if failed['status'] != 401 or failed['headers'].get('x-api-key') != '(left out)':
            raise SystemExit(f'the 401 was recorded as {failed}')
        if vanished['status'] is not None or not vanished['failed']:
            raise SystemExit(f'the upstream that never answered was recorded as {vanished}')
        if [r['path'] for r in recorded('unnamed', 1)] != ['/v1/models'] or (Path(root) / 'away').exists():
            raise SystemExit(f'the GET was recorded in {os.listdir(Path(root) / ".gateway")}')
        leaked = [str(f) for f in Path(root).rglob('*') if f.is_file() and b'secret-' in f.read_bytes()]
        if leaked:
            raise SystemExit(f'credentials written to {leaked}')
        # The gateway forwards images, but never puts a second copy in its recording.
        image = {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'iVBORw0KGgo='}}
        picture = json.dumps({'model': 'claude-test', 'messages': [{'role': 'user', 'content': [image, image]}]}).encode()
        through('POST', '/gateway/v1/messages', picture, sent).read()
        if forwarded[-1][3] != picture or 'iVBORw0KGgo=' in json.dumps(recorded('abc-123', 4)):
            raise SystemExit('the gateway changed or recorded an image')
        return f'{len(forwarded)} requests through the gateway'
    finally:
        app.terminate()
        mock.shutdown()


def clauded(tls, ca) -> str:
    """A Claude Code session, on a provider whose command runs fake_claude.py, in its sandbox: a turn
    streams its reply to the page and joins the log, the first starting Claude Code's session and the
    rest resuming it, Claude Code run with the stream-json flags and the session's model, unable to
    write outside its workspace, its requests going through the gateway (on the network, though the
    sandbox has none) (the session named in
    x-connectome-session) and its cost joining the session's, with the plan's limits it said. A call Claude Code asks about waits for
    the page: allowed, it runs; denied, its result is the denial; always allowed, the next call to its
    tool doesn't ask, and the tool is the session's to toggle. A call one of Claude Code's subagents makes
    is asked about whole (its tool, input and subagent), since the log, which has only Claude Code's
    own messages, doesn't have it; the subagent's stream stays out of the page. Its questions
    (AskUserQuestion) wait for the user's answers, which the call runs with, even when the tool is
    always allowed; declined, its result says so; with the session's questions off, Claude Code runs
    without the tool (--disallowedTools AskUserQuestion). In a channel, Claude Code posts there with
    message_channel from this server's MCP server for the session, which it runs without asking, its
    system prompt saying the channels it's in. What the user says while
    a turn runs goes to Claude Code at once, shown as with Claude Code until it takes it in, after the
    call it's on, where the log has it, the turn going on with it; said during the turn's reply, it's
    a turn of its own in the same run, which the turn waits for. The context shown is the last request's
    prompt, not the sum of the turn's that Claude Code's result counts. Its memories form after its
    turns, each written by a run of Claude Code of its own, on the session's model, with no tools,
    Claude Code's least system prompt and no session kept, its requests through the gateway as they came (the
    session's thread, which would fold them, waits on the run), told the library's request as a transcript
    (calls and results written out), its reasoning left out of the memory. A stopped turn ends at once, its reply as
    far as it came in the log, and what Claude Code hadn't taken in yet is the next turn. A Claude Code session can't have a companion, or go on without a
    message; it forks at any message, its fork resuming its conversation there as its own. A subagent Claude Code runs in the background keeps the turn, and Claude Code, going till
    its turn on what the subagent came to has ended."""
    streamed.set()   # the upstream answers at once: this part has its own process, so the gateway part waits as before
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls, Upstream)
    os.environ['CLAUDE_CONFIG_DIR'] = os.environ['FAKE_CONFIG'] = tempfile.mkdtemp()   # where Claude Code (fake_claude) keeps its conversations, and the app finds them to fork one
    app = launch(root, port, ca, '--upstream', f'https://localhost:{mock_port}')
    del os.environ['CLAUDE_CONFIG_DIR']
    runs = lambda: [json.loads(line) for line in Path(work, 'claude-runs.jsonl').read_text().splitlines()]
    log = lambda: [(m['participant'], m['content']) for m in call(port, '/api/s/cc/messages')]

    def refused(path, body):
        try:
            call(port, path, body)
            raise SystemExit(f'{path} took {body}')
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
    try:
        configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['providers']['code'] = {'base': '', 'key': '', 'models': ['fake'], 'command': [os.path.realpath(sys.executable), str(HERE / 'fake_claude.py')]}
        everything['sandbox']['rw'] = []   # so the test's temporary directory, beside the workspace, is outside the sandbox
        everything['sandbox']['network'] = False   # which Claude Code keeps all the same, to reach the gateway
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'cc', 'workspace': work})
        call(port, '/api/s/cc/settings', {'provider': 'code', 'model': 'fake', 'sandbox': True})
        if (offered := call(port, '/api/s/cc')['tools']) != ['Bash', 'Edit', 'Write', 'NotebookEdit', 'WebFetch', 'WebSearch']:   # to allow ahead, before Claude Code has said its own
            raise SystemExit(f'before its first run, a Claude Code session offers the tools {offered}')
        if (said := say(port, 'cc', 'hello')[0]) != 'You said: hello':
            raise SystemExit(f'Claude Code\'s reply streamed as {said!r}')
        state = call(port, '/api/s/cc')
        session, run = state['settings'].get('claude_session'), runs()[0]
        flags = ['--input-format', 'stream-json', '--output-format', 'stream-json', '--permission-prompt-tool', 'stdio', '--model', 'fake', '--session-id', session,
                 '--settings', '{"sandbox":{"enabled":false}}', '--setting-sources', '']   # Claude Code's own sandbox off: bubblewrap is the session's
        if not session or any(run['args'][run['args'].index(flag) + 1] != value for flag, value in zip(flags[::2], flags[1::2])) or not {'--print', '--replay-user-messages'} <= set(run['args']):
            raise SystemExit(f'Claude Code ran as {run["args"]}, the session keeping {session}')
        if not run['outside_failed'] or run['gateway'] != 200:
            raise SystemExit(f'in its sandbox Claude Code wrote outside its workspace ({not run["outside_failed"]}), and the gateway answered {run["gateway"]}')
        if log() != [('user', [{'type': 'text', 'text': 'hello'}]), ('assistant', [{'type': 'text', 'text': 'You said: hello'}])]:
            raise SystemExit(f'the log has {log()}')
        recording = Path(root, '.gateway', session, 'exchanges.jsonl')
        for _ in range(100):   # the hub writes it once the answer has gone
            if recording.exists():
                break
            time.sleep(0.05)
        exchange = json.loads(recording.read_text().splitlines()[0])
        limits = state.get('limits') or {}
        if (limits.get('five_hour'), limits.get('seven_day')) != ({'utilization': 0.26, 'resetsAt': 1792970400}, {'utilization': 0.07, 'resetsAt': 1793300400}) or not limits.get('at'):
            raise SystemExit(f'the plan\'s limits, as Claude Code said them, show as {limits}')
        if exchange['headers'].get('x-connectome-session') != 'cc' or state['spent']['total']['cost'] != 0.01:
            raise SystemExit(f'the gateway recorded {exchange["headers"]}, the session spent {state["spent"]}')
        asked = len(seen['asked'])
        if (said := say(port, 'cc', 'call Write')[0]) != 'Calling.It ran.' or seen['asked'][asked:] != ['Write'] or runs()[1]['args'][-2:] != ['--resume', session]:
            raise SystemExit(f'an allowed call streamed as {said!r}, asked about {seen["asked"][asked:]}, Claude Code run as {runs()[1]["args"]}')
        call_ = {'type': 'tool_use', 'id': 'toolu_1', 'name': 'Write', 'input': {'file_path': 'x.txt'}}
        if log()[2:] != [('user', [{'type': 'text', 'text': 'call Write'}]), ('assistant', [{'type': 'text', 'text': 'Calling.'}, call_]),
                         ('user', [{'type': 'tool_result', 'toolUseId': 'toolu_1', 'content': 'did it'}]), ('assistant', [{'type': 'text', 'text': 'It ran.'}])]:
            raise SystemExit(f'the allowed call was logged as {log()[2:]}')
        say(port, 'cc', 'call Write', {'Write': 'deny'})
        if log()[-2] != ('user', [{'type': 'tool_result', 'toolUseId': 'toolu_1', 'content': "the user didn't allow this call", 'isError': True}]):
            raise SystemExit(f'the denied call was logged as {log()[-2]}')
        raw = [json.loads(line) for line in Path(root, 'cc', 'messages.jsonl').read_text().splitlines()]   # each message keeps where Claude Code's conversation has it
        if not all(m.get('source') for m in raw if m['participant'] == 'assistant' or m['content'][0]['type'] == 'tool_result'):   # a turn's first message is logged before Claude Code starts: it's found in Claude Code's file
            raise SystemExit(f'the log keeps Claude Code\'s entries {[m.get("source") for m in raw]}')
        call(port, '/api/s/cc/fork', {'at': 3, 'name': 'cc-fork'})   # forked at the reply that called Write: Claude Code's conversation forks there
        if (forked := call(port, '/api/s/cc-fork')['settings']).get('claude_fork') != {'session': session, 'at': raw[3]['source']} or forked.get('claude_session'):
            raise SystemExit(f'a Claude Code session forked at {raw[3]} keeps {forked.get("claude_fork")}, {forked.get("claude_session")}')
        if say(port, 'cc-fork', 'hello again')[0] != 'You said: hello again' or runs()[-1]['args'][-5:] != ['--resume', session, '--resume-session-at', raw[3]['source'], '--fork-session']:
            raise SystemExit(f'the fork\'s first turn ran Claude Code as {runs()[-1]["args"]}')
        own = call(port, '/api/s/cc-fork')['settings']
        if not own.get('claude_session') or own['claude_session'] == session or 'claude_fork' in own:
            raise SystemExit(f'the fork keeps {own.get("claude_session")}, {own.get("claude_fork")}, after its first turn')
        call(port, '/api/s/cc/fork', {'at': 2, 'name': 'cc-told'})   # at the turn's first message, logged before Claude Code started: found in its conversation's file
        file = [json.loads(line) for path in Path(os.environ.get('FAKE_CONFIG', ''), 'projects').glob('*/*.jsonl') if path.stem == session for line in path.read_text().splitlines()]
        told = next((e['uuid'] for e in file if e['type'] == 'user' and e['message']['content'][0].get('text') == 'call Write'), None)
        if raw[2].get('source') or not told or call(port, '/api/s/cc-told')['settings'].get('claude_fork') != {'session': session, 'at': told} \
                or say(port, 'cc-told', 'from the first message')[0] != 'You said: from the first message':
            raise SystemExit(f'a fork at the turn\'s first message ({raw[2]}) keeps {call(port, "/api/s/cc-told")["settings"].get("claude_fork")}, its entry {told}')
        say(port, 'cc-fork', 'and again')
        say(port, 'cc', 'the parent goes on')
        if runs()[-2]['args'][-2:] != ['--resume', own['claude_session']] or runs()[-1]['args'][-2:] != ['--resume', session]:
            raise SystemExit(f'the fork then ran as {runs()[-2]["args"][-2:]}, its parent as {runs()[-1]["args"][-2:]}')
        say(port, 'cc', 'call Edit', {'Edit': 'always'})
        asked = len(seen['asked'])
        if say(port, 'cc', 'call Edit')[0] != 'Calling.It ran.' or seen['asked'][asked:] or call(port, '/api/s/cc')['tools'] != ['Bash', 'Write', 'Edit']:   # the tools fake_claude says it has, then the one allowed
            raise SystemExit(f'a call to a tool always allowed asked about {seen["asked"][asked:]}, the tools listed are {call(port, "/api/s/cc")["tools"]}')
        asked = len(seen['asked'])
        said = say(port, 'cc', 'delegate Bash')[0]
        logged_ids = [b.get('id') or b.get('toolUseId') for _, content in log() for b in content]
        if said != 'Delegating.The subagent did it.' or seen['asked'][asked:] != ['Bash'] or seen['approvals'][-1] != {'id': 'toolu_sub', 'tool': 'Bash', 'input': {'command': 'touch sub'}, 'agent': 'agent-1'} \
                or 'toolu_sub' in logged_ids or 'toolu_agent' not in logged_ids:
            raise SystemExit(f'a subagent\'s call streamed as {said!r}, asked as {seen["approvals"][-1]}, the log holding calls {logged_ids}')
        def meanwhile(first, cue, then, until='end'):
            """A turn on `first` as a page following it hears it, `then` said when `cue` streams in: the
            turns it heard start, the queues it heard, and its last event, `until`'s."""
            r, events = following(port, 'cc')
            with r:
                next(events)
                call(port, '/api/s/cc/say', {'text': first})
                turns, queues = [], []
                for event in events:
                    turns += [event['turn']] if 'turn' in event else []
                    queues += [event['queue']] if 'queue' in event else []
                    if event.get('text') == cue or event.get('calling') == cue:
                        then()
                    if until in event:
                        return turns, queues, event
        text = lambda t: [{'type': 'text', 'text': t}]
        before, processes = len(log()), len(runs())
        turns, queues, end = meanwhile('wait', 'Bash', lambda: call(port, '/api/s/cc/say', {'text': 'and also this'}))
        handed = [q for queue in queues for q in queue if q.get('handed')]
        wait_call = {'type': 'tool_use', 'id': 'toolu_wait', 'name': 'Bash', 'input': {'command': 'sleep'}}
        if log()[before:] != [('user', text('wait')), ('assistant', text('Working.') + [wait_call]), ('user', [{'type': 'tool_result', 'toolUseId': 'toolu_wait', 'content': 'slept'}]),
                              ('user', text('and also this')), ('assistant', text('Also: and also this.'))] \
                or len(turns) != 1 or end['end'] is not None or [q['text'] for q in handed[:1]] != ['and also this'] or queues[-1] != []:
            raise SystemExit(f'a message said during a call was logged as {log()[before:]}, in turns {turns}, the queue heard as {queues}')
        if (prompt := call(port, '/api/s/cc')['prompt']) != 1200:   # the context is the last request's prompt, not the turn's sum (15)
            raise SystemExit(f'after a turn of two requests, of 1000 and 1200 tokens, the session shows a context of {prompt}')
        before = len(log())
        turns, queues, end = meanwhile('linger', 'Lingering', lambda: call(port, '/api/s/cc/say', {'text': 'after the reply'}), until='done')
        if log()[before:] != [('user', text('linger')), ('assistant', text('Lingering done.')), ('user', text('after the reply')), ('assistant', text('You said: after the reply'))] \
                or len(turns) != 1 or len(runs()) != processes + 2:
            raise SystemExit(f'a message said during a reply was logged as {log()[before:]}, in turns {turns}, Claude Code run {len(runs()) - processes} times')
        stopped = time.monotonic()

        def stop():
            nonlocal stopped
            call(port, '/api/s/cc/say', {'text': 'pending one'})
            time.sleep(0.5)   # the session's thread hands it to Claude Code, which doesn't take it in before the stop
            call(port, '/api/s/cc/stop', {})
            stopped = time.monotonic()
        turns, queues, event = meanwhile('hang', 'Working', stop)
        if event['end'] != 'Stopped by the user.' or time.monotonic() - stopped > 5:
            raise SystemExit(f'a stopped turn ended {event} after {time.monotonic() - stopped:.1f} s')
        expected = [('assistant', text('Working')), ('user', text('pending one')), ('assistant', text('You said: pending one'))]
        for _ in range(100):   # the next turn starts as the stopped one's job ends
            if log()[-3:] == expected:
                break
            time.sleep(0.05)
        if log()[-3:] != expected:
            raise SystemExit(f'after a stop with a message Claude Code hadn\'t taken in, the log ends {log()[-3:]}')
        settle(port, 'cc')   # that turn is done, so a page following the session next hears none of it
        story = ' '.join(f'word{i}' for i in range(1500))   # past a chunk's 595 tokens, so chunks close and their memories form
        for n in range(3):
            say(port, 'cc', f'part {n}: {story}')
        memories = call(port, '/api/s/cc/layer/1')
        heard = seen.get('memories heard', {}).get('cc', [])
        if why := misreported(heard, [call(port, f'/api/s/cc/layer/{n}?from=0') for n in range(len(call(port, '/api/s/cc')['layers']))]):
            raise SystemExit(f'Claude Code\'s memories: {why}')
        if {m['stage'] for m in heard} != set(STAGES):
            raise SystemExit(f'the pages heard Claude Code\'s memories in the stages {sorted({m["stage"] for m in heard})}')
        runs_of = [json.loads(line) for line in Path(work, 'claude-memories.jsonl').read_text().splitlines()]
        flags = {flag: runs_of[0]['args'][runs_of[0]['args'].index(flag) + 1] for flag in ('--model', '--tools', '--system-prompt')}
        told = runs_of[0]['transcript']
        if not memories or not all(m['text'].startswith('I remember ') and 'recall' not in m['text'] for m in memories) or len(runs_of) != len(memories) \
                or flags != {'--model': 'fake', '--tools': '', '--system-prompt': ''} or runs_of[0]['max_tokens'] != '20000' or {r['gateway'] for r in runs_of} != {200}:
            raise SystemExit(f'memories formed as {[m["text"] for m in memories]}, Claude Code run for them {len(runs_of)} times as {runs_of[:1] and runs_of[0]["args"]}')
        if abs(call(port, '/api/s/cc')['spent']['memories']['cost'] - 0.002 * len(runs_of)) > 1e-9:
            raise SystemExit(f'{len(runs_of)} memories\' runs cost the session {call(port, "/api/s/cc")["spent"].get("memories")}')
        if not told.startswith('This is part of your conversation in this session') or '\n\n[user]\nhello' not in told or '[Context Manager]\nSystem: You will soon form a new memory' not in told \
                or '[called Write with {"file_path":"x.txt"}]' not in told or "[Write's result: did it]" not in told:
            raise SystemExit(f'the first memory was asked for as {told[:1500]}')
        colors, pets = 'What is your favorite color?', 'Which pets do you like?'
        given = {'answers': {colors: 'Blue', pets: 'Cats, Dogs'}, 'annotations': {colors: {'notes': 'navy if possible'}}}
        told = f'The user answered: "{colors}"="Blue" notes: navy if possible, "{pets}"="Cats, Dogs"'
        if (said := say(port, 'cc', 'question', {'AskUserQuestion': given})[0]) != f'Heard: {told}' or log()[-2] != ('user', [{'type': 'tool_result', 'toolUseId': 'toolu_q', 'content': told}]):
            raise SystemExit(f'answered questions came back as {said!r}, logged as {log()[-2]}')
        call(port, '/api/s/cc/settings', {'questions': False})
        say(port, 'cc', 'hello again')
        if runs()[-1]['args'][runs()[-1]['args'].index('--disallowedTools') + 1:][:1] != ['AskUserQuestion']:
            raise SystemExit(f'with questions off, Claude Code ran as {runs()[-1]["args"]}')
        call(port, '/api/s/cc/settings', {'questions': True})
        call(port, '/api/s/cc/settings', {'allow': ['AskUserQuestion']})   # questions only the user can answer, so they ask all the same
        asked = len(seen['asked'])
        say(port, 'cc', 'question', {'AskUserQuestion': 'deny'})
        if seen['asked'][asked:] != ['AskUserQuestion'] or log()[-2] != ('user', [{'type': 'tool_result', 'toolUseId': 'toolu_q', 'content': 'The user declined to answer the questions.', 'isError': True}]):
            raise SystemExit(f'questions always allowed asked {seen["asked"][asked:]}, declined, were logged as {log()[-2]}')
        call(port, '/api/channels', {'name': 'lounge'})   # in a channel, Claude Code posts there with this server's tool, which it runs without asking
        call(port, '/api/s/cc/channel', {'channel': 'lounge', 'per_day': 5})
        asked = len(seen['asked'])
        if (said := say(port, 'cc', 'post lounge hi from claude')[0]) != "Listed ['message_channel', 'run_job', 'jobs', 'stop_job', 'web_search'], initialized 202." or seen['asked'][asked:] \
                or [(p['from'], p['text']) for p in call(port, '/api/c/lounge/posts')] != [('cc', 'hi from claude')]:
            raise SystemExit(f'Claude Code\'s post said {said!r}, asked about {seen["asked"][asked:]}, the channel has {call(port, "/api/c/lounge/posts")}')
        # the session's MCP server answers only with the session's token, which Claude Code got in its config; without it, 403
        try:
            call(port, '/mcp/cc', {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list', 'params': {}})
            raise SystemExit('the MCP server answered a request without the session\'s token')
        except urllib.error.HTTPError as e:
            if e.code != 403:
                raise SystemExit(f'the MCP server refused a request without the session\'s token with {e.code}, not 403')
        posted = [b for _, content in log() for b in content if b.get('toolUseId') == 'toolu_post']
        system = runs()[-1]['args'][runs()[-1]['args'].index('--append-system-prompt') + 1]
        if posted != [{'type': 'tool_result', 'toolUseId': 'toolu_post', 'content': [{'type': 'text', 'text': 'Posted in #lounge; no one else there listens now, but the user reads it. You have 4 of your 5 posts a day left there.'}]}] \
                or 'channels #lounge (at most 5 posts a day): mcp__connectome__message_channel posts there.' not in system:
            raise SystemExit(f'Claude Code\'s post was logged as {posted}, its system prompt appended {system!r}')
        call(port, '/api/s/cc/channel', {'channel': 'lounge', 'leave': True})
        before, processes = len(log()), len(runs())   # a subagent in the background: the turn goes on, Claude Code running, till its turn on what the subagent came to
        say(port, 'cc', 'background')
        if [(who, [b.get('text') or b.get('name') or b['type'] for b in content]) for who, content in log()[before:]] != \
                [('user', ['background']), ('assistant', ['Agent']), ('user', ['tool_result']), ('assistant', ['Launched.']), ('assistant', ['Got PONG.'])] or len(runs()) != processes + 1:
            raise SystemExit(f'a turn with a subagent in the background logged {log()[before:]}, Claude Code run {len(runs()) - processes} times')
        call(port, '/api/s/cc/settings', {'allow': ['Edit', 'Bash']})   # the guard: Bash always allowed, yet a destructive command is denied, saying why, and a risky one asks
        asked = len(seen['asked'])
        said = say(port, 'cc', 'shell rm -rf ~')[0]
        risky = say(port, 'cc', 'shell git reset --hard', {'Bash': 'deny'})[0]
        if not said.startswith('Denied: Blocked by the guard [fs_recursive_delete_protected]') or seen['asked'][asked:] != ['Bash'] \
                or 'git_reset_hard' not in seen['approvals'][-1].get('why', '') or not risky.startswith('Denied:'):
            raise SystemExit(f'Claude Code\'s rm -rf ~ came to {said!r}, git reset --hard to {risky!r}, asking {seen["asked"][asked:]}')
        call(port, '/api/s/cc/settings', {'reasoning_effort': 'xhigh'})   # how hard it thinks: Claude Code's --effort
        say(port, 'cc', 'hello with effort')
        efforts = [r['args'][r['args'].index('--effort') + 1] if '--effort' in r['args'] else None for r in runs()[-2:]]
        call(port, '/api/s/cc/settings', {'reasoning_effort': None})
        say(port, 'cc', 'hello without')
        if efforts[-1] != 'xhigh' or '--effort' in runs()[-1]['args']:
            raise SystemExit(f'with reasoning_effort xhigh, then none, Claude Code ran with --effort {efforts[-1]}, then as {runs()[-1]["args"]}')
        refused('/api/s/cc/fork', {'at': 1, 'name': 'cc-fork'})
        refused('/api/s/cc/companion', {'name': 'pal', 'goal': 'help'})
        r, events = following(port, 'cc')
        with r:
            next(events)
            call(port, '/api/s/cc/continue', {})
            ended = next(e for e in events if 'end' in e)['end']
        if 'goes on from a message' not in (ended or ''):
            raise SystemExit(f'a Claude Code session went on without a message: {ended}')
        return f'{len(runs())} Claude Code turns, {len(log())} messages logged'
    finally:
        app.terminate()
        mock.shutdown()


def attached(tls, ca) -> str:
    """Uploads and what a session reads outside its workspace. A file uploaded into a session goes into
    WORKSPACE/uploads under its own name (its last part only), a taken one numbered before its
    extension, and the answer says where; a session without a workspace, or a POST without the
    x-connectome header, is refused. In its sandbox, a session reads (never writes) the channels it's in,
    and its own logs once the user lets it, never another session's nor settings.json; its context
    message says where they are. The guard, on by default, refuses a destructive command though bash is
    always allowed, and asks about a risky one, saying why; off, neither. A workspace's files come at
    their own paths, sandboxed, a :N link at its line, a folder listed, and nothing outside a workspace."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)

    def upload(name, file_name, data, headed=True):
        request = urllib.request.Request(f'http://127.0.0.1:{port}/api/s/{name}/upload?name={urllib.parse.quote(file_name)}', data=data, headers={'x-connectome': '1'} if headed else {})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as error:
            return error.code
    try:
        configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['sandbox'].update(rw=[], network=False)   # /tmp, where root is, out of sight
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'up', 'workspace': work})
        call(port, '/api/sessions', {'name': 'other'})
        got = [upload('up', 'a b.txt', b'hello'), upload('up', 'a b.txt', b'again'), upload('up', '../evil.txt', b'x' * 70000), upload('up', 'noext', b'')]
        if got != [{'path': 'uploads/a b.txt', 'bytes': 5}, {'path': 'uploads/a b-2.txt', 'bytes': 5}, {'path': 'uploads/evil.txt', 'bytes': 70000}, {'path': 'uploads/noext', 'bytes': 0}] \
                or Path(work, 'uploads', 'a b-2.txt').read_bytes() != b'again' or Path(work, 'evil.txt').exists():
            raise SystemExit(f'uploads answered {got}, the workspace has {sorted(os.listdir(Path(work, "uploads")))}')
        if (refused := [upload('other', 'x.txt', b'x'), upload('up', 'x.txt', b'x', headed=False), upload('up', '', b'x')]) != [400, 403, 400]:
            raise SystemExit(f'uploads that should be refused answered {refused}')
        say(port, 'other', 'echo hi')
        call(port, '/api/channels', {'name': 'lounge'})
        call(port, '/api/s/up/channel', {'channel': 'lounge'})   # inputs off: it reads the channel, but hears nothing
        call(port, '/api/c/lounge/post', {'text': 'echo hello lounge'})
        call(port, '/api/s/up/settings', {'sandbox': True, 'logs': True, 'allow': ['bash']})
        mine, theirs, lounge = Path(root, 'up', 'messages.jsonl'), Path(root, 'other', 'messages.jsonl'), Path(root, '.channels', 'lounge')
        command = f'grep -c participant {mine}; cat {theirs} 2>&1; cat {lounge}/posts.jsonl | grep -c "hello lounge"; touch {lounge}/x 2>&1; touch {mine.parent}/x 2>&1; cat {root}/settings.json 2>&1'
        last = lambda: [b for m in call(port, '/api/s/up/messages') for b in m['content'] if b['type'] == 'tool_result'][-1]['content']
        say(port, 'up', 'call ' + json.dumps([['bash', {'command': command}]]))
        lines = last().splitlines()
        if not lines[0].isdigit() or lines[1:] != [f'cat: {theirs}: No such file or directory', '1', f"touch: cannot touch '{lounge}/x': Read-only file system",
                                                   f"touch: cannot touch '{mine.parent}/x': Read-only file system", f'cat: {root}/settings.json: No such file or directory', '', '[exit code 1]']:
            raise SystemExit(f'in its sandbox, with its logs, the session read {last()!r}')
        context = [words(m) for m in call(port, '/api/s/up/messages') if m['participant'] == 'context'][-1]
        if f'your own logs, in {mine.parent}' not in context or f'{lounge}/posts.jsonl' not in context:
            raise SystemExit(f'the context message says {context!r}')
        say(port, 'up', 'echo next')
        Path(work, 'notes.md').write_text('one\ntwo <b>\nthree\n')   # a workspace's files at their own paths: a page sandboxed, a file at a line, a folder listed
        Path(work, 'page.html').write_text('<script src="app.js"></script>')
        Path(work, 'app.js').write_text('document.title = "ran"')
        Path(work, 'odd name %.txt').write_text('odd')
        os.symlink(root, os.path.join(work, 'out'))
        status, headers, body = fetched(port, f'{work}/page.html')
        policy = headers.get('content-security-policy', '')
        if status != 200 or not headers['content-type'].startswith('text/html') or 'sandbox' not in policy or 'allow-same-origin' in policy:
            raise SystemExit(f'a workspace\'s page came as {status} {headers}')
        for asked in ['notes.md:2', 'notes.md:2:7']:
            status, headers, _ = fetched(port, f'{work}/{asked}')
            if status != 302 or headers['location'] != urllib.parse.quote(f'{work}/notes.md') + '?line=2#L2':
                raise SystemExit(f'{asked} came as {status} {headers}')
        status, headers, body = fetched(port, urllib.parse.quote(f'{work}/notes.md') + '?line=2')
        if status != 200 or '<tr id="L2" class="at">' not in body or 'two &lt;b&gt;' not in body:
            raise SystemExit(f'notes.md at line 2 came as {status}: {body[:300]}')
        if fetched(port, urllib.parse.quote(f'{work}/odd name %.txt'))[2] != 'odd' or 'notes.md' not in fetched(port, work)[2]:
            raise SystemExit('a file with an odd name, or the workspace\'s listing, didn\'t come')
        for outside in [f'{root}/settings.json', f'{work}/../{os.path.basename(root)}/settings.json', f'{work}/out/settings.json', '/etc/hostname', f'{work}/missing.txt']:
            if (status := fetched(port, urllib.parse.quote(outside))[0]) != 404:
                raise SystemExit(f'{outside}, outside every workspace or missing, came as {status}')
        listed = {s['name']: s['modified'] for s in call(port, '/api/sessions')}   # when each last changed: its log's last message, for Recent and the order
        if not listed['up'] > listed['other'] > 0:
            raise SystemExit(f'up, which has messages, and other, which has none, last changed at {listed}')
        say(port, 'up', 'call ' + json.dumps([['bash', {'command': 'rm -rf ~'}]]))   # the guard, on by default: refused though bash is always allowed
        if not last().startswith('Blocked by the guard [fs_recursive_delete_protected]'):
            raise SystemExit(f'rm -rf ~ gave {last()!r}')
        say(port, 'up', 'echo next')
        asked = len(seen['asked'])
        say(port, 'up', 'call ' + json.dumps([['bash', {'command': 'git reset --hard'}]]), {'bash': 'deny'})   # risky: asks all the same
        if seen['asked'][asked:] != ['bash'] or 'git_reset_hard' not in seen['approvals'][-1].get('why', '') or last() != "the user didn't allow this call":
            raise SystemExit(f'git reset --hard asked {seen["asked"][asked:]}, as {seen["approvals"][-1]}, and gave {last()!r}')
        say(port, 'up', 'echo next')
        call(port, '/api/s/up/settings', {'guard': False})
        asked = len(seen['asked'])
        say(port, 'up', 'call ' + json.dumps([['bash', {'command': 'git reset --hard 2>&1 | head -c 0'}]]))
        if seen['asked'][asked:]:
            raise SystemExit(f'with the guard off, git reset --hard asked {seen["asked"][asked:]}')
        call(port, '/api/s/up/settings', {'guard': True})
        say(port, 'up', 'echo next')
        # background jobs: declared in every session, failing while off, so turning them on changes nothing the provider reads
        prompts = lambda: [json.loads(l) for l in Path(root, 'up', 'prompt.jsonl').read_text().splitlines()]
        before = prompts()
        if [d['name'] for d in before[-1]['tools'] if 'job' in d['name']] != ['run_job', 'jobs', 'stop_job']:
            raise SystemExit(f'the prompt declares {[d["name"] for d in before[-1]["tools"]]}')
        say(port, 'up', 'call ' + json.dumps([['run_job', {'name': 'hi', 'command': 'echo job-said-hi'}]]))
        if last() != 'the user has turned background jobs off':
            raise SystemExit(f'with jobs off, run_job gave {last()!r}')
        call(port, '/api/s/up/settings', {'jobs': True})
        asked = len(seen['asked'])
        say(port, 'up', 'call ' + json.dumps([['run_job', {'name': 'hi', 'command': 'echo job-said-hi'}]]))
        if seen['asked'][asked:] != ['run_job'] or not last().startswith('Started job hi.'):
            raise SystemExit(f'run_job asked {seen["asked"][asked:]} and gave {last()!r}')
        heard = lambda: [b['text'] for m in call(port, '/api/s/up/messages') if m['participant'] == 'jobs' for b in m['content'] if b['type'] == 'text']
        for _ in range(100):
            if any('Job hi ended: exit code 0' in t and 'job-said-hi' in t for t in heard()): break
            time.sleep(0.1)
        else:
            raise SystemExit(f'the job\'s end never came to the session: {heard()}')
        if len(prompts()) != len(before):
            raise SystemExit('turning jobs on changed the prompt')
        # a tool the server gains joins the prompt once, at the next step, at the end of its tools
        older = {**before[-1], 'id': len(before), 'tools': [d for d in before[-1]['tools'] if 'job' not in d['name']]}
        with open(Path(root, 'up', 'prompt.jsonl'), 'a') as f: f.write(json.dumps(older) + '\n')
        time.sleep(1)   # the turn the job's end started
        say(port, 'up', 'echo next')
        if [d['name'] for d in prompts()[-1]['tools'][-3:]] != ['run_job', 'jobs', 'stop_job'] or len(prompts()) != len(before) + 2:
            raise SystemExit(f'a prompt without the job tools became {[d["name"] for d in prompts()[-1]["tools"]]}, in {len(prompts())} records')
        call(port, '/api/s/up/settings', {'jobs': False})
        call(port, '/api/s/up/settings', {'logs': False})
        say(port, 'up', 'call ' + json.dumps([['bash', {'command': f'cat {mine} 2>&1 | head -c 200'}]]))
        if last() != f'cat: {mine}: No such file or directory\n\n[exit code 0]':
            raise SystemExit(f'with its logs off, the session read {last()!r}')
        file_views(port, root, work, everything['sandbox'])
        return f'{len(got)} uploads, and a sandbox that reads its channel and, when let, its logs'
    finally:
        app.terminate()
        mock.shutdown()


def file_views(port, root, work, sandbox):
    """File links follow a change of workspace; images hold no stored bytes. A missing,
    replaced or no-longer-readable image is unavailable on the page and in later requests."""
    call(port, '/api/sessions', {'name': 'art', 'workspace': work})
    settings = lambda **changes: call(port, '/api/s/art/settings', changes)
    settings(images=True, allow=['read_image'], sandbox=True)
    other = Path(tempfile.mkdtemp())
    (other / 'notes.md').write_text('new workspace')
    for mode in ('files', 'paths'):
        prefix = f'/api/s/art/{mode}/'
        if fetched(port, prefix + 'notes.md')[2] != Path(work, 'notes.md').read_text():
            raise SystemExit(f'{prefix} did not resolve inside the first workspace')
        for path in ['out/settings.json', '%2e%2e/' + Path(root).name + '/settings.json', '%2fetc/hostname']:
            if fetched(port, prefix + path)[0] != 404:
                raise SystemExit(f'{prefix}{path} escaped the workspace')
        if fetched(port, prefix + 'notes.md:2')[1].get('location') != prefix + 'notes.md?line=2#L2':
            raise SystemExit('a line link lost the session')
    settings(workspace=str(other))
    if any(fetched(port, f'/api/s/art/{mode}/notes.md')[2] != 'new workspace' for mode in ('files', 'paths')) \
            or fetched(port, '/api/s/up/files/notes.md')[2] != Path(work, 'notes.md').read_text() \
            or fetched(port, '/api/s/art/paths' + urllib.parse.quote(f'{work}/odd name %.txt'))[2] != 'odd':
        raise SystemExit('changing a workspace did not update only that session’s file links')
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        png = Path(tmp, 'preview.png')
        data = b'\x89PNG\r\n\x1a\n' + b'sample' * 1024
        png.write_bytes(data)
        Path(tmp, 'outside.png').symlink_to('/etc/hostname')
        def images(*paths):
            say(port, 'art', 'call ' + json.dumps([['read_image', {'path': str(path)}] for path in paths]))
            return [m for m in call(port, '/api/s/art/messages') if any(b['type'] == 'tool_result' for b in m['content'])][-1]['content']
        # /tmp isn't mounted in this test; read_image must not add it to the sandbox.
        if not images(png)[0].get('isError'):
            raise SystemExit('read_image bypassed the sandbox')
        call(port, '/api/sandbox', {**sandbox, 'ro': sandbox['ro'] + [tmp]})
        results = images(Path(tmp, 'outside.png'), png)
        if not results[0].get('isError') or 'outside the workspace' not in results[0]['content'] \
                or results[1].get('isError') or 'preview' not in results[1]:
            raise SystemExit(f'bad /tmp image results: {results}')
        if fetched(port, str(png))[0] != 404 or fetched(port, '/api/s/art/paths' + str(png))[0] != 404:
            raise SystemExit('the temporary file itself was served')
        saved = results[1]['preview']
        url = '/api/s/art/image?' + urllib.parse.urlencode(saved)
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{url}', timeout=10) as r:
            if r.headers['Content-Type'] != 'image/png' or r.headers['Cache-Control'] != 'no-store' or r.read() != data:
                raise SystemExit('the original image must be available without caching')
        if fetched(port, url.replace('block=1', 'block=0'))[0] != 404:
            raise SystemExit('a failed read had an image preview')
        encoded = base64.b64encode(data)
        if encoded.decode() != seen['results'][-1][1]['content'][1]['source']['data']:
            raise SystemExit('the model did not receive the image')
        record = json.loads(Path(root, 'art', 'messages.jsonl').read_text().splitlines()[saved['message']])
        ref = record['content'][saved['block']]['content'][1]['source']
        if ref['type'] != 'file' or ref['encodedBytes'] != len(encoded) or 'data' in ref:
            raise SystemExit('read_image stored data rather than a file reference')
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/s/art/export', timeout=10) as exported:
            if encoded in exported.read():
                raise SystemExit('session export embedded an image')
        if any(encoded in f.read_bytes() or data in f.read_bytes() for f in Path(root).rglob('*') if f.is_file()):
            raise SystemExit('the session saved the image in a log or a separate file')
        call(port, '/api/sandbox', sandbox)
        if fetched(port, url)[0] != 404:
            raise SystemExit('preview bypassed a sandbox change')
        call(port, '/api/sandbox', {**sandbox, 'ro': sandbox['ro'] + [tmp]})
        png.write_bytes(data[:-1] + b'!')   # same path, type and length but not the image that was read
        if fetched(port, url)[0] != 404:
            raise SystemExit('a different image was served as the original')
        png.write_bytes(data)
        if fetched(port, url)[0] != 200:
            raise SystemExit('the original file was not read again')
        png.unlink()
        if fetched(port, url)[0] != 404:
            raise SystemExit('the preview survived removal of the original file')
        seen['wire'] = []
        say(port, 'art', 'echo after removal')
        latest = next(req for kind, req in seen.pop('wire') if kind == 'messages' and not req.get('tool_choice'))
        if '[image unavailable]' not in json.dumps(latest) or encoded.decode() in json.dumps(latest):
            raise SystemExit('the model was not told about the missing image')
        call(port, '/api/sandbox', sandbox)

def scheduled(tls, ca) -> str:
    """Schedules, with a gap of 1 s between a line's firings (--schedule-gap): the session writes its
    crontab with bash, in its sandbox, and each line's message comes to it from cron at its times, a
    turn of its own; a line it can't read it's told of. A crontab edited by hand, with no step to read
    it after, is read again at once (inotify): an @at line fires once, and a line taken out stops. The
    page sees when each line fires next. A line due while the server was down fires once as it comes
    back, not once a missed time. A fired.jsonl the library can't read (a hand edit) fails neither the
    line nor the hub, and a session whose log it can't read is listed as broken, its requests answered
    with why, the rest as they are. With Schedule off, nothing fires."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--schedule-gap', '1')
    crontab = Path(root, '.schedules', 'clock', 'crontab')
    crons = lambda: [words(m) for m in call(port, '/api/s/clock/messages') if m['participant'] == 'cron']
    said = lambda what: [t for t in crons() if t.startswith(what)]
    local = lambda t: time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t))

    def until(check, seconds, why):
        for _ in range(int(seconds * 10)):
            if check():
                return
            time.sleep(0.1)
        raise SystemExit(f'{why}: cron said {crons()}')
    try:
        configure(root, f'https://localhost:{mock_port}', 12000, 2381, 595.25)
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['sandbox'].update(rw=[], network=False)   # /tmp, where root is, out of sight
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'clock', 'workspace': work})
        call(port, '/api/s/clock/settings', {'sandbox': True, 'schedule': True, 'allow': ['bash']})
        say(port, 'clock', 'call ' + json.dumps([['bash', {'command': f"printf '@every 2s echo tick\\nnot a line\\n' > {crontab}"}]]))
        until(lambda: len(said('echo tick')) >= 2, 10, 'a line written in the sandbox never fired twice')
        if not any('line 2, "not a line"' in t for t in crons()):
            raise SystemExit(f'a line that can\'t be read was never told of: {crons()}')
        context = [words(m) for m in call(port, '/api/s/clock/messages') if m['participant'] == 'context'][-1]
        if f'Your schedule is the file {crontab}' not in context:
            raise SystemExit(f'the context message says {context!r}')
        fired = [json.loads(line) for line in Path(root, 'clock', 'fired.jsonl').read_text().splitlines()]
        if any(b['at'] - a['at'] < 1 for a, b in zip(fired, fired[1:])) or {f['line'] for f in fired} != {'@every 2s echo tick'}:
            raise SystemExit(f'fired as {fired}')
        once = f'@at {local(time.time() + 2)} echo once'
        crontab.write_text(once + '\n')   # by hand: no step reads it
        until(lambda: said('echo once'), 8, 'an @at line written by hand never fired')
        ticks = len(said('echo tick'))
        time.sleep(3)
        if len(said('echo once')) != 1 or len(said('echo tick')) != ticks:
            raise SystemExit(f'after the hand edit, cron said {crons()}')
        shown = call(port, '/api/s/clock/schedule')
        if shown['lines'] != [{'line': once, 'next': None}] or shown['errors']:
            raise SystemExit(f'the page sees the schedule as {shown}')
        call(port, '/api/s/clock/schedule', {'text': '@every 3s echo again\n'})   # from the page
        until(lambda: said('echo again'), 8, 'a line saved from the page never fired')
        settle(port, 'clock')
        app.terminate()
        app.wait()
        time.sleep(7)   # two or three times missed
        before = len([l for l in Path(root, 'clock', 'fired.jsonl').read_text().splitlines() if 'echo again' in l])
        app = launch(root, port, ca, '--schedule-gap', '1')
        time.sleep(2)
        caught_up = [l for l in Path(root, 'clock', 'fired.jsonl').read_text().splitlines() if 'echo again' in l]
        if len(caught_up) != before + 1:
            raise SystemExit(f'after 7 s down, a line every 3 s fired {len(caught_up) - before} times as the server came back')
        with open(Path(root, 'clock', 'fired.jsonl'), 'a') as fired:   # a hand edit the library can't read, as the line goes on firing
            fired.write('not a record\n')
        Path(root, 'broken').mkdir()                                    # and a session whose log it can't read
        Path(root, 'broken', 'messages.jsonl').write_text('{"participant": "user"}\n')
        again = len(said('echo again'))
        until(lambda: len(said('echo again')) > again, 10, 'with its fired.jsonl unreadable, a line stopped firing')
        listed = {s['name']: s for s in call(port, '/api/sessions')}
        if listed['clock']['messages'] == 0 or 'broken' not in listed['broken']:
            raise SystemExit(f'with a session\'s log unreadable, the sessions listed as {listed}')
        try:
            call(port, '/api/s/broken/messages')
            raise SystemExit('the messages of a log that can\'t be read were answered')
        except urllib.error.HTTPError as error:
            if error.code != 400 or "can't be read" not in json.loads(error.read())['error']:
                raise
        call(port, '/api/s/clock/settings', {'schedule': False})
        settle(port, 'clock')
        quiet = len(crons())
        time.sleep(4)
        if len(crons()) != quiet:
            raise SystemExit(f'with Schedule off, cron still said {crons()[quiet:]}')
        return f'{len(crons())} messages from cron, one caught up after a restart'
    finally:
        app.terminate()
        mock.shutdown()


modeled = []   # the requests Model took, as it took them


def content(message) -> list:
    """A message's blocks: a string's is one of text."""
    return message['content'] if isinstance(message['content'], list) else [{'type': 'text', 'text': message['content']}]


def signature(request, before) -> str:
    """A reasoning block's signature, as Model writes it: what it binds (the system prompt, the tools and
    the messages `before` it, cache breakpoints and earlier reasoning aside), hashed, and as long as a
    real signature, about 500 tokens."""
    bare = lambda b: {k: v for k, v in b.items() if k != 'cache_control'}
    bound = [[bare(b) for b in request.get('system', [])], request.get('tools'), [[m['role'], [bare(b) for b in content(m) if b['type'] != 'thinking']] for m in before]]
    return hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest() + '.' + 'x' * 2000


def unfit(request) -> str | None:
    """Why the Messages API would refuse a Claude Code session's request, if it would: a first message
    not the user's, a system message that doesn't follow the user's, a call not answered in the user's
    turn after it or a result that answers none (a role's consecutive messages join as one turn), a
    call's id twice, more than four cache breakpoints, a turn that doesn't end with the user's; or a
    reasoning block that isn't the conversation's as it is (preserved thinking)."""
    messages = request['messages']
    if not messages or messages[0]['role'] != 'user':
        return f'the first message is {messages[:1]}'
    if any(m['role'] == 'system' and before['role'] != 'user' for before, m in zip(messages, messages[1:])):
        return 'a system message after another\'s'
    breakpoints = sum('cache_control' in b for m in messages for b in content(m)) + sum('cache_control' in b for b in request.get('system', []))
    if breakpoints > 4:
        return f'{breakpoints} cache breakpoints'
    turns = []
    for m in messages:
        if m['role'] == 'system':
            continue
        if turns and turns[-1][0] == m['role']:
            turns[-1][1].extend(content(m))
        else:
            turns.append((m['role'], list(content(m))))
    if turns[-1][0] != 'user':
        return 'the conversation ends with the assistant\'s'
    calls = [b['id'] for _, blocks in turns for b in blocks if b['type'] == 'tool_use']
    if len(calls) != len(set(calls)):
        return f'calls of the same id: {calls}'
    for (role, blocks), (_, after) in zip(turns, turns[1:]):
        uses, answered = [b['id'] for b in blocks if b['type'] == 'tool_use'], [b['tool_use_id'] for b in after if b['type'] == 'tool_result']
        if role == 'assistant' and sorted(uses) != sorted(answered):
            return f'calls {uses} answered by {answered}'
    if any(b['type'] == 'tool_result' for b in turns[0][1]):
        return 'results first'
    for i, m in enumerate(messages):
        if any(b['type'] == 'thinking' and b['signature'] != signature(request, messages[:i]) for b in content(m)):
            return f'messages.{i}: Invalid `signature` in `thinking` block. The block is bound to a different conversation.'
    return None


class Model(BaseHTTPRequestHandler):
    """Claude as a Claude Code session's requests reach it through the gateway: it refuses what the API
    would (unfit), and replies with reasoning first, signed: to results, 'Ran it.'; to 'run COMMAND', a
    call to Bash; to anything else, 'Noted.' A prompt's usage is a quarter of its request's bytes."""
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(body := self.rfile.read(int(self.headers['content-length'])))
        if self.headers.get('x-claude-code-session-id') != 'memory':   # a memory's run's request, which fake_claude.py makes to see it answered
            modeled.append(request)
        if problem := unfit(request):
            seen['problems'].append(problem)
            data = json.dumps({'type': 'error', 'error': {'type': 'invalid_request_error', 'message': problem}}).encode()
            self.send_response(400)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        last = next(m for m in reversed(request['messages']) if m['role'] != 'system')
        said = ' '.join(b['text'] for b in content(last) if b['type'] == 'text')
        reply, stop = [{'type': 'text', 'text': 'Noted.'}], 'end_turn'
        if any(b['type'] == 'tool_result' for b in content(last)):
            reply = [{'type': 'text', 'text': 'Ran it.'}]
        elif said.startswith('run '):
            reply, stop = [{'type': 'tool_use', 'id': f'toolu_{len(modeled)}', 'name': 'Bash', 'input': {'command': said[4:]}}], 'tool_use'
        reply.insert(0, {'type': 'thinking', 'thinking': '', 'signature': signature(request, request['messages'])})
        events = [('message_start', {'message': {'id': f'msg_{len(modeled)}', 'role': 'assistant', 'content': [], 'usage': {'input_tokens': len(body) // 4, 'output_tokens': 1}}})]
        for i, block in enumerate(reply):
            if block['type'] == 'tool_use':
                events += [('content_block_start', {'index': i, 'content_block': {**block, 'input': {}}}),
                           ('content_block_delta', {'index': i, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}})]
            elif block['type'] == 'thinking':
                events += [('content_block_start', {'index': i, 'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''}}),
                           ('content_block_delta', {'index': i, 'delta': {'type': 'signature_delta', 'signature': block['signature']}})]
            else:
                events += [('content_block_start', {'index': i, 'content_block': {'type': 'text', 'text': ''}}),
                           ('content_block_delta', {'index': i, 'delta': {'type': 'text_delta', 'text': block['text']}})]
            events.append(('content_block_stop', {'index': i}))
        events += [('message_delta', {'delta': {'stop_reason': stop}, 'usage': {'output_tokens': 5}}), ('message_stop', {})]
        data = ''.join(f'event: {kind}\ndata: {json.dumps({"type": kind, **fields})}\n\n' for kind, fields in events).encode()
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def folded(tls, ca) -> str:
    """A Claude Code session's requests folded by the gateway (fake_claude.py --converse, which sends
    its whole conversation with every request, to Model, which refuses reasoning whose conversation
    changed): until memories stand for part of the context, a request goes as Claude Code sent it; past
    fold_above, at a turn's start, it goes with the context up to its last memory (the Context Manager's
    question, the memories, the last of them last) in place of the oldest of Claude Code's messages, then the rest of them as
    Claude Code sent them, from one that starts a turn or a reply; their reasoning from before that
    changed goes, and none that's still the conversation's (what goes before it unchanged since it was
    written), which Model takes; what goes ahead changes only as the context folds, smaller, as a
    change costs the cache and the reasoning; what the log doesn't have of the messages folded, Claude Code's
    reminders and its system messages (not one that tells of a message said mid-turn, which the
    log has), goes ahead of the memories; a request past fold_above folds during a turn's calls too, as at
    its start, memories forming between its steps, Claude Code's next request held for them, even when a
    result is big enough to be in the newest memory itself (the memory before it then goes ahead, and
    Claude Code's messages hold the rest). The prompts the requests had calibrate
    the compiles. Claude Code runs with its own compaction off, and the log has every message."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls, Model)
    app = launch(root, port, ca, '--upstream', f'https://localhost:{mock_port}')
    try:
        configure(root, f'https://localhost:{mock_port}', 20000, 3500, 200)
        everything = json.loads(Path(root, 'settings.json').read_text())
        everything['providers']['code'] = {'base': '', 'key': '', 'models': ['fake'], 'command': [os.path.realpath(sys.executable), str(HERE / 'fake_claude.py'), '--converse']}
        Path(root, 'settings.json').write_text(json.dumps(everything))
        call(port, '/api/sessions', {'name': 'cf', 'workspace': work})
        call(port, '/api/s/cf/settings', {'provider': 'code', 'model': 'fake', 'fold_above': 7000, 'fold_to': 5500})
        said = [f'run echo {n}' if n % 3 == 2 else f'part {n}: ' + ' '.join(f'word{n}x{i}' for i in range(60)) for n in range(18)]
        said[5], said[14] = 'run wait', 'run cat big'   # a message said during a call; a result past fold_above, mid-turn
        said.insert(6, 'and also this')
        for text in said:
            if text == 'and also this':
                continue
            if text != 'run wait':
                say(port, 'cf', text)
                continue
            r, events = following(port, 'cf')
            with r:
                next(events)
                job = call(port, '/api/s/cf/say', {'text': text})['job']
                for event in events:
                    if event.get('calling') == 'Bash':
                        call(port, '/api/s/cf/say', {'text': 'and also this'})
                    if event.get('done') == job:
                        break
        sent = [json.loads(line) for line in Path(work, 'claude-requests.jsonl').read_text().splitlines()]
        if seen['problems'] or len(modeled) != len(sent):
            raise SystemExit(f'the model refused {seen["problems"][:1]}; Claude Code sent {len(sent)} requests, the model got {len(modeled)}')
        bare = lambda messages: [{**m, 'content': [b for b in content(m) if b['type'] != 'thinking']} for m in messages]
        label = json.loads(Path(root, 'settings.json').read_text())['presets']['default']['config']['summary_label']
        first, ahead, kept, midturn, taken = None, None, 0, 0, 0
        for n, (claude, got) in enumerate(zip(sent, modeled)):
            mine, theirs = claude['body']['messages'], got['messages']
            if not any(b.get('text') == label for b in content(theirs[0])):   # the Context Manager's question: folded
                if first is not None or got != claude['body']:
                    raise SystemExit(f'request {n} went unfolded{" after a fold" if first is not None else ", not as Claude Code sent it"}: {json.dumps(theirs)[:400]}')
                continue
            first = n if first is None else first
            cut = next((c for c in range(len(mine)) if bare(theirs[len(theirs) - len(mine) + c:]) == bare(mine[c:])), None)
            if cut is None or {k: v for k, v in got.items() if k != 'messages'} != {k: v for k, v in claude['body'].items() if k != 'messages'}:
                raise SystemExit(f'request {n} ends with none of Claude Code\'s messages as it sent them, or not its fields: {json.dumps(theirs)[-600:]}')
            before = theirs[:len(theirs) - len(mine) + cut]
            standing = [content(before[0])[0].get('text', ''), before[1]['role'], content(before[1])]   # what the log hasn't: Claude Code's reminders, its environment
            if standing != [mine[0]['content'][0]['text'] if cut else label, 'system' if cut else 'assistant', [{'type': 'text', 'text': '# Environment\nYou run in a fake.'}] if cut else standing[2]]:
                raise SystemExit(f'request {n} goes ahead with {json.dumps(before[:2])[:400]}, not Claude Code\'s reminders and its environment')
            if before[-1]['role'] != 'assistant' or not content(before[-1])[-1].get('text', '').startswith('I remember ') or mine[cut]['role'] == 'system' \
                    or any(b['type'] == 'tool_result' for b in content(mine[cut])) or any(b['type'] == 'thinking' for m in before for b in content(m)):
                raise SystemExit(f'request {n} folded as {json.dumps(before)[:600]}, then Claude Code\'s from {json.dumps(mine[cut])[:200]}')
            starts = not any(b['type'] == 'tool_result' for b in content(next(m for m in reversed(mine) if m['role'] != 'system')))
            midturn += before != ahead and ahead is not None and not starts   # a fold during a turn's calls, past fold_above as at its start
            if before != ahead and ahead is not None and cut <= taken:   # a fold, taking more of Claude Code's messages, not an unfold as calibration moves
                raise SystemExit(f'what goes before Claude Code\'s messages changed at request {n}, taking them up from their {cut}th, not past their {taken}th')
            ahead, taken = before, cut
            for i, m in enumerate(mine[cut:]):   # reasoning that's still the conversation's stays
                at = len(before) + i
                for b in content(m):
                    still = b['type'] == 'thinking' and b['signature'] == signature(got, theirs[:at])
                    if still and b not in content(theirs[at]):
                        raise SystemExit(f'request {n} left out reasoning that was still the conversation\'s, of message {cut + i}')
                    kept += still
        if first is None or kept == 0 or midturn == 0:
            raise SystemExit(f'the context never folded (first folded request {first}), no reasoning was kept after a fold ({kept}), or none folded mid-turn ({midturn})')
        if len(modeled[first]['messages']) >= len(sent[first]['body']['messages']) or len(json.dumps(modeled[first])) >= len(json.dumps(modeled[first - 1])):
            raise SystemExit(f'the first fold, of request {first}, made it no smaller')
        memories = [json.loads(line)['at'] for line in Path(work, 'claude-memories.jsonl').read_text().splitlines()]   # each run's request answered, not held (claude part)
        held = [n for n, r in enumerate(sent) if any(r['sent'] < at < r['answered'] for at in memories)]
        if not held or any(n < first or len(json.dumps(modeled[n])) >= len(json.dumps(sent[n]['body'])) for n in held):
            raise SystemExit(f'no request waited for the memories its fold took, or one that waited went unfolded: {held}, folded from {first}')
        runs = [json.loads(line) for line in Path(work, 'claude-runs.jsonl').read_text().splitlines()]
        if {r['compact'] for r in runs} != {'1'} or {r['blocking'] for r in runs if r['args'][-2] in ('--session-id', '--resume')} != {'1000000000'}:   # its own refusal of a long prompt off too
            raise SystemExit(f'Claude Code ran with DISABLE_COMPACT {[r["compact"] for r in runs]}, CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE {[r["blocking"] for r in runs]}')
        if abs(call(port, '/api/s/cf')['multiplier'] - 1) < 0.05:   # Model's prompts are a quarter of a request's bytes, which the library prices higher
            raise SystemExit(f'the price multiplier learnt nothing from the requests\' prompts: {call(port, "/api/s/cf")["multiplier"]}')
        logged = [words(m) for m in call(port, '/api/s/cf/messages') if m['participant'] == 'user' and words(m)]
        if logged != said or not Path(root, 'cf', 'prefixes.jsonl').exists():
            raise SystemExit(f'the log has {len(logged)} of the {len(said)} messages said, or no record of what went ahead')
        return f'{len(sent)} Claude Code requests, folded from the {first + 1}th, {midturn} mid-turn, {len(held)} held while memories formed, {kept} reasoning blocks kept after folds'
    finally:
        app.terminate()
        mock.shutdown()


def progressed(tls, ca) -> str:
    """A memory forming, as the pages see it, and as a page that comes in during it (a tab opened again,
    a reload) sees it at once, from the server: in its prefill, then amid its reasoning (the mock holds
    its reply at each, so nothing new comes meanwhile), which of those due it is, what it forms, the
    stage's tokens, and the time the stage has taken, which goes on from there; then its text, and
    the memory formed; then the job's next, whose request fails once and starts again."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca, '--no-bash')
    held, heard = queue.Queue(), []

    def comes_in():
        """A page that comes in now, and the first memory's progress it hears, which it must hear at once."""
        r, events = following(port, 'slow', timeout=3)
        return r, events, next(e['memory'] for e in events if 'memory' in e)

    def heard_until(events, stage, job):
        """The memories' progress a page hears, to the first in `stage` (None: to the job's end)."""
        for e in events:
            if 'memory' in e:
                heard.append(e['memory'])
                if e['memory']['stage'] == stage:
                    return e['memory']
            if e.get('done') == job:
                if stage is None:
                    return None
                raise SystemExit(f'the job ended before a memory\'s {stage}: {heard}')
    same = lambda a, b: {k: v for k, v in a.items() if k != 'elapsed'} == {k: v for k, v in b.items() if k != 'elapsed'}
    try:
        configure(root, f'https://localhost:{mock_port}/v1', 4000 + JOBS, 400, 200)
        call(port, '/api/sessions', {'name': 'slow'})
        seen['forgetful'] = True                                         # the memories due wait, their requests failing
        for t in range(8):
            call(port, '/api/s/slow/say', {'text': f'Message {t}: ' + ' '.join(f'word{t}x{i}' for i in range(80))})
            settle(port, 'slow')
        seen['forgetful'], seen['held'] = False, held
        r, events = following(port, 'slow')
        with r:
            next(events)
            job = call(port, '/api/s/slow/say', {'text': 'Message 4: on we go'})['job']
            prefill = heard_until(events, 'prefill', job)
            time.sleep(0.3)
            b, _, came = comes_in()
            with b:
                if not same(came, prefill) or came['elapsed'] < prefill['elapsed'] + 0.3 or (prefill['k'], prefill['level']) != (1, 1) or prefill['of'] < 2:
                    raise SystemExit(f'in its prefill, a memory was {prefill}, and to a page that came in 0.3 s later {came}')
            held.put('on')                                               # its reply comes, and stops amid its reasoning
            thinking = heard_until(events, 'thinking', job)
            time.sleep(0.3)
            c, c_events, came = comes_in()
            with c:
                if came['stage'] != 'thinking' or came['tokens'] < thinking['tokens'] or came['elapsed'] < thinking['elapsed'] + 0.3 or not same({**came, 'tokens': 0}, {**thinking, 'tokens': 0}):
                    raise SystemExit(f'amid its reasoning, a memory was {thinking}, and to a page that came in 0.3 s later {came}')
                seen['held'], seen['memory fails once'] = None, True     # the next memory's request fails once, and is tried again
                held.put('on')
                heard_until(events, None, job)
                later = []
                for e in c_events:                                       # the page that came in goes on with it
                    if 'memory' in e:
                        later.append(e['memory'])
                    if e.get('done') == job:
                        break
        state = call(port, '/api/s/slow')
        layers = [call(port, f'/api/s/slow/layer/{n}?from=0') for n in range(len(state['layers']))]
        starts = [m['k'] for m in heard if m['stage'] == 'prefill']   # a request tried again starts in prefill again
        if why := misreported(heard, layers):
            raise SystemExit(why)
        formed = sum(len(layer) for layer in layers[1:])
        if starts[:3] != [1, 2, 2] or starts[2:] != list(range(2, formed + 1)) or not any(m['stage'] == 'generating' for m in later) \
                or any(m['of'] != max(m['k'], len(layers[0])) for m in heard):   # every chunk's L1 (the context can't fold without them, so none is held back), then each merge
            raise SystemExit(f'the job\'s memories started as {starts}, of {sorted({m["of"] for m in heard})}, {len(layers[1])} formed of {len(layers[0])} chunks; the page that came in heard {later[-1:]} after')
        return f'{formed} memories, {prefill["of"]} due at first, heard in {len(heard)} updates, the second tried again, and by pages that came in during the first\'s prefill and reasoning'
    finally:
        seen['held'], seen['memory fails once'] = None, False
        app.terminate()
        mock.shutdown()


def contexted(tls, ca) -> str:
    """A session's prompt, its system prompt and every tool's definition, as its first request sent it, in
    every request after (a fork's too), however its settings change; the session's name in none of it;
    what changes, and who it is, in its context message instead: the system prompt it now has, its
    workspace, the tools it can't use, and for a fork, what it was forked from; each before the message
    it came with, and with nothing changed, a restart appends none."""
    port, root, mock_port, work = free_port(), tempfile.mkdtemp(), free_port(), tempfile.mkdtemp()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    seen['wire'] = []
    said = lambda name: [words(m) for m in call(port, f'/api/s/{name}/messages') if m['participant'] == 'context']
    sent = lambda: [(r.get('system'), json.dumps(r.get('tools'))) for kind, r in seen['wire'] if kind == 'messages' and CONTEXT_SAYS in json.dumps(r['messages'])]
    try:
        configure(root, f'https://localhost:{mock_port}/v1', 20000, 4000, 1000)
        call(port, '/api/sessions', {'name': 'wren-alpha'})
        call(port, '/api/s/wren-alpha/settings', {'system': 'Keep the light.'})
        say(port, 'wren-alpha', 'Message 0: the first night')
        first = said('wren-alpha')
        call(port, '/api/s/wren-alpha/settings', {'system': 'Keep the light, and log the ships.', 'workspace': work, 'images': True})
        say(port, 'wren-alpha', 'Message 1: ships at dusk')
        changed = said('wren-alpha')
        order = [(m['participant'], words(m)) for m in call(port, '/api/s/wren-alpha/messages')]
        before = [order[i + 1] for i, (who, _) in enumerate(order) if who == 'context']   # each context message goes before the message it came with
        if [(who, text[:9]) for who, text in before] != [('user', 'Message 0'), ('user', 'Message 1')]:
            raise SystemExit(f'the context messages came before {before}, in {[who for who, _ in order]}')
        at = call(port, '/api/s/wren-alpha')['messages'] - 1
        call(port, '/api/s/wren-alpha/fork', {'at': at, 'name': 'wren-beta'})
        say(port, 'wren-beta', 'Message 2: a fork of the night')
        forked, prompts = said('wren-beta'), set(sent())
        app.terminate()
        app.wait()
        app = launch(root, port, ca)                                    # restarted: the context message is known again from the log
        say(port, 'wren-beta', 'Message 3: after a restart')
        if said('wren-beta') != forked:
            raise SystemExit(f'after a restart, with nothing changed, the fork\'s context messages went from {len(forked)} to {len(said("wren-beta"))}')
        tools = json.loads(next(iter(prompts))[1]) if prompts else []
        names = {t['name'] for t in tools}
        if len(prompts) != 1 or next(iter(prompts))[0] != 'Keep the light.' or 'wren' in json.dumps(list(prompts)) \
                or not {'bash', 'edit', 'read_image', 'web_search', 'message', 'finish', 'message_channel', 'ask_user'} <= names:
            raise SystemExit(f'the requests carried {len(prompts)} prompts: {str(prompts)[:600]}')
        if len(first) != 1 or 'You are the session wren-alpha.' not in first[0] or 'read_image (the user has turned images off)' not in first[0] or 'You have no workspace' not in first[0] \
                or 'system prompt' in first[0]:
            raise SystemExit(f'the first context message said {first}')
        if len(changed) != 2 or 'The user has changed your system prompt. It now reads:\n\nKeep the light, and log the ships.' not in changed[1] \
                or f'Your workspace is {work}: bash, edit and read_image work there' not in changed[1] or 'read_image (' in changed[1]:
            raise SystemExit(f'after the settings changed, the context messages said {changed}')
        if forked[-1:] == changed[-1:] or f'You are the session wren-beta, a fork of wren-alpha from its message {at}.' not in forked[-1] or not forked[-1].startswith(CHANGES_SAY) \
                or 'log the ships' in forked[-1]:   # only what changed: its name; the parent's whole message is still in its context
            raise SystemExit(f'the fork\'s context messages said {forked}')
        # Joining a first channel affects a sandbox binding and enables a tool, but the channel
        # section says both. Inspect the actual text sent, not the private context_state snapshot.
        call(port, '/api/channels', {'name': 'harbor'})
        call(port, '/api/s/wren-beta/channel', {'channel': 'harbor', 'inputs': True})
        say(port, 'wren-beta', 'Message 4: the harbor')
        update = said('wren-beta')[-1]
        if not update.startswith(CHANGES_SAY) or len(update.split('\n\n')) != 2 or 'channels #harbor: message_channel posts there' not in update \
                or '/harbor/posts.jsonl' not in update or update not in [b.get('text') for m in seen['wire'][-1][1]['messages'] for b in m['content']]:
            raise SystemExit(f'joining a channel should send only its section, got {update!r}')
        call(port, '/api/s/wren-beta/channel', {'channel': 'harbor', 'leave': True})
        say(port, 'wren-beta', 'Message 5: leaving')
        left = said('wren-beta')[-1]
        if not left.startswith(CHANGES_SAY) or left.split('\n\n')[1:] != ["You're in no channel now: message_channel is unavailable."]:
            raise SystemExit(f'leaving a channel sent {left!r}')
        return f'a session\'s prompt kept through a new system prompt, a workspace, images and a fork, its {len(names)} tools declared from the first; {len(changed)} context messages, and its fork\'s'
    finally:
        app.terminate()
        mock.shutdown()


def tiled(tls, ca) -> str:
    """One stream follows six fully independent sessions. Layouts are shared across pages."""
    port, root, mock_port = free_port(), tempfile.mkdtemp(), free_port()
    mock = serve(mock_port, tls)
    app = launch(root, port, ca)
    try:
        configure(root, f'https://localhost:{mock_port}', WINDOW, 1948, 487)
        names = [f'chat{i}' for i in range(6)]
        for name in names:
            call(port, '/api/sessions', {'name': name})
            call(port, f'/api/s/{name}/draft', {'text': f'draft {name}'})
        rows = [{'axis': 'x', 'sizes': [1, 2, 1], 'items': [{'session': n} for n in group]} for group in (names[:3], names[3:])]
        new = {'revision': 0, 'layouts': [{'name': 'Desk', 'root': {'axis': 'y', 'sizes': [1, 1], 'items': rows}}]}
        saved = call(port, '/api/tiles', new)
        if saved != {**new, 'revision': 1} or saved != call(port, '/api/tiles'):
            raise SystemExit(f'the saved layout changed: {saved}')
        for route, bad in [('tiles', new), ('tiles', {**saved, 'layouts': [{'name': 'bad', 'root': {'session': '../x'}}]}),
                           ('tiles/stream', {'sessions': ['../x']}), ('tiles/stream', {'sessions': names * 2})]:
            try:
                call(port, f'/api/{route}', bad)
                raise SystemExit(f'{route} accepted {bad}')
            except urllib.error.HTTPError as e:
                if e.code != 400: raise
        request = urllib.request.Request(f'http://127.0.0.1:{port}/api/tiles/stream', data=json.dumps({'sessions': names}).encode(), headers={'x-connectome': '1'})
        with urllib.request.urlopen(request, timeout=10) as stream:
            def take():
                line = stream.readline()
                if not line.strip(): raise SystemExit('tile stream stalled or closed')
                return json.loads(line)
            for expected in names:
                name, event = take()
                if name != expected or event['state']['draft'] != f'draft {expected}':
                    raise SystemExit(f'wrong initial tile {name}: {event}')
            for name in names:
                call(port, f'/api/s/{name}/say', {'text': 'echo reply for ' + name})
            received = {name: [] for name in names}
            settled = set()
            while len(settled) < len(names):
                name, event = take()
                if 'message' in event: received[name].append(event['message'])
                if 'state' in event:
                    messages = received[name]
                    if words(messages[-1]).strip() != f'reply for {name}' or messages != call(port, f'/api/s/{name}/messages'):
                        raise SystemExit(f'{name}: wrong messages on the tile stream: {messages}')
                    settled.add(name)
        if any(call(port, '/api/status', {}).get(n) != 'unseen' for n in names):
            raise SystemExit('following tiles marked sessions as seen')
        return 'six sessions, one stream, separate messages and drafts'
    finally:
        app.terminate()
        mock.shutdown()


def part(name, run, done):
    """A part of the test in a process group of its own, which its apps and their servers join, so
    that killing the group stops them all: (name, its summary or None, why it failed or None, counts)."""
    os.setpgrp()
    try:
        done.put((name, run(), None, seen))
    except SystemExit as failed:
        done.put((name, None, str(failed), seen))
    except Exception as e:
        lines = [frame.lineno for frame in traceback.extract_tb(e.__traceback__) if frame.filename == __file__]
        done.put((name, None, f'{type(e).__name__}: {e} (test_app.py lines {lines})', seen))


def main(turns=60):
    turns = int(turns)
    if not os.environ.get('CONNECTOME_WEB'):
        build = subprocess.run(['cargo', 'build', '--release', '--quiet', '-p', 'connectome-web'], cwd=HERE.parent, capture_output=True, text=True)
        if build.returncode:
            print(build.stderr)
            return 1
    tempfile.tempdir = tempfile.mkdtemp()   # every part's directories, removed at the end whatever happens
    ca, cert, key = certificates(tempfile.mkdtemp())
    forked = multiprocessing.get_context('fork')
    done, baseline = forked.Queue(), forked.Queue()
    parts = {'chat': lambda: chatted(turns, (cert, key), ca, baseline), 'tools': lambda: tooled((cert, key), ca, baseline), 'large': lambda: streamed_large((cert, key), ca),
             'companion': lambda: accompanied((cert, key), ca), 'lifted': lambda: lifted((cert, key), ca), 'channels': lambda: channeled((cert, key), ca),
             'tiles': lambda: tiled((cert, key), ca), 'boards': lambda: boarded((cert, key), ca), 'gateway': lambda: gatewayed((cert, key), ca),
             'claude': lambda: clauded((cert, key), ca), 'fold': lambda: folded((cert, key), ca), 'spliced': lambda: spliced((cert, key), ca),
             'moved': lambda: moved((cert, key), ca), 'queued': lambda: queued((cert, key), ca), 'progress': lambda: progressed((cert, key), ca), 'context': lambda: contexted((cert, key), ca), 'attached': lambda: attached((cert, key), ca), 'scheduled': lambda: scheduled((cert, key), ca)}
    running = [forked.Process(target=part, args=(name, run, done)) for name, run in parts.items()]
    summaries, totals, failure = {}, {'chat': 0, 'memory': 0, 'bytes': 0, 'largest': 0}, None
    try:
        for p in running:
            p.start()
        for _ in running:
            name, summary, failed, counts = done.get(timeout=300)
            if failed:
                failure = f'{name}: {failed}'
                break
            summaries[name] = summary
            totals = {k: max(v, counts[k]) if k == 'largest' else v + counts[k] for k, v in totals.items()}
    finally:
        for p in running:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):   # it ended, or never got its own group
                p.kill()
            p.join()
        shutil.rmtree(tempfile.tempdir)
    if failure:
        print(failure)
        return 1
    print(f'{totals["chat"]} chat turns and {totals["memory"]} memory requests; {summaries["chat"]}; {totals["bytes"] // 1024} KB of requests streamed '
          f'(largest {totals["largest"] // 1024} KB); {summaries["tools"]}; {summaries["large"]}; {summaries["companion"]}; {summaries["lifted"]}; {summaries["channels"]}; {summaries["boards"]}; {summaries["tiles"]}; {summaries["gateway"]}; {summaries["claude"]}; {summaries["fold"]}; {summaries["spliced"]}; {summaries["moved"]}; {summaries["queued"]}; {summaries["progress"]}; {summaries["context"]}; {summaries["attached"]}; {summaries["scheduled"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
