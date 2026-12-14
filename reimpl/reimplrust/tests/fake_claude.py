"""A fake of Claude Code's headless mode, as connectome-web runs it (app/src/claude.rs): JSON lines in
and out, the Agent SDK's control requests among them. It answers the initialize request, says it has
started (its session id, from --session-id or --resume), and takes a turn on each message it's sent,
in order, echoing each as it takes it in (--replay-user-messages): one sent during a turn after the
step it's on (a call's result), or as a turn of its own once the turn's reply is done. Its turns:

- 'call TOOL': a reply of text, then a call to TOOL that it asks about (can_use_tool), its result
  what the answer let it do, then text saying so;
- 'delegate TOOL': text, then a call to a subagent (Agent), whose own call to TOOL it asks about, the
  subagent's messages and stream marked as the subagent's (parent_tool_use_id);
- 'wait': text, then a call to Bash that doesn't ask, whose result comes once a message has come
  (or after 10 s), which it takes in then, its reply then saying what that message said;
- 'linger': text that takes 1.5 s to finish, so a message comes during it;
- 'question': two questions (AskUserQuestion, one of them multiSelect), whose result is what the answer
  gave, told as Claude Code tells it ("The user answered: …"), or the denial; its reply says it;
- 'hang': text, then nothing, as a turn the user will stop;
- 'shell COMMAND': a call to Bash running COMMAND that it asks about (can_use_tool), its reply 'Ran.',
  or 'Denied: ' and the denial's message;
- 'background': a subagent launched in the background (Agent), its result that it was launched, and
  text, its result ending the turn; then, 1.5 s on, the task done and a turn of its own on what it
  came to, as Claude Code 2.1 runs one while its input is open (background_tasks_changed,
  task_started, task_notification, then a new init and a reply);
- 'post CHANNEL TEXT': a call to message_channel on the MCP server named connectome in its --mcp-config,
  over HTTP as Claude Code's client speaks to one (initialize, the initialized notification, tools/list,
  tools/call), asked about unless --allowedTools names it; its result the server's, its reply the
  tools the server listed;
- anything else: 'You said: …'.

It says each message's entry in its conversation (uuid), as Claude Code does; with --fork-session (and
--resume-session-at) it starts a session of its own, a new id, and resumes nothing more.

Run with --converse, it is Claude Code as the gateway sees it instead: it keeps its conversation
(claude-conversation-SESSION.json in its working directory, which a resumed run reads again) and
sends all of it with each request to its ANTHROPIC_BASE_URL, a reply each, as Claude Code does: its
first message with reminder blocks before what the user said and a system message after it, a cache
breakpoint on its system prompt and its last message; it streams the reply that comes back, asks
about each call (can_use_tool; but a command 'wait…', which it runs without asking, and which lasts
until a message comes), sends the results (a command with 'big' in it has a long one), with what it
was told meanwhile in a system message after them, as Claude Code does, and asks again, until a reply
calls nothing. Each request goes into claude-requests.jsonl: what it sent, and when it sent it and
had its answer.

Run with --no-session-persistence, as a memory's run is, it writes what it was run with and told
(its arguments, CLAUDE_CODE_MAX_OUTPUT_TOKENS, the transcript, when, and the status of a request to
its ANTHROPIC_BASE_URL, as Claude Code makes them) into claude-memories.jsonl instead, and
answers with a memory (and reasoning, which isn't the memory's): how many parts the user said in it,
streamed in pieces if it's run with --include-partial-messages.
Each run says the plan's limits as it starts (a rate_limit_event): 26% of the 5-hour window, 7% of the
7-day one.

Each request's prompt is 1000 tokens, 1200 after a call's result, while the result's tokens sum the
turn's (as Claude Code's do), here always 15 in. Each run first writes into its working directory's claude-runs.jsonl what it was run with (its
arguments, whether a write outside that directory failed, as in a sandbox, and the status of a request
to its ANTHROPIC_BASE_URL with ANTHROPIC_CUSTOM_HEADERS), then streams its reply in pieces and gives
each finished block as Claude Code does. It ends with a result once the turn has, and exits when its
input closes."""
import json
import os
import queue
import sys
import threading
import time
import urllib.request

args = sys.argv[1:]
remembering, conversing = '--no-session-persistence' in args, '--converse' in args
session = 'memory' if remembering else args[args.index('--session-id') + 1] if '--session-id' in args else args[args.index('--resume') + 1]
if '--fork-session' in args:   # resumed where --resume-session-at says, as a session of its own
    import uuid
    session = str(uuid.uuid4())


# its conversation's file, as Claude Code keeps it (CLAUDE_CONFIG_DIR/projects/DIR/SESSION.jsonl): each
# entry it says, chained by parentUuid; a fork's starts with its parent's, up to --resume-session-at
CONVERSATIONS = os.environ.get('CLAUDE_CONFIG_DIR') and os.path.join(os.environ['CLAUDE_CONFIG_DIR'], 'projects', 'fake')
chain_end = None
if CONVERSATIONS and not remembering:
    os.makedirs(CONVERSATIONS, exist_ok=True)
    def entries(sid):
        try:
            return [json.loads(line) for line in open(os.path.join(CONVERSATIONS, sid + '.jsonl'))]
        except FileNotFoundError:
            return []
    if '--fork-session' in args:
        kept, at = [], args[args.index('--resume-session-at') + 1]
        for e in entries(args[args.index('--resume') + 1]):
            kept.append({**e, 'sessionId': session})
            if e['uuid'] == at:
                break
        else:
            print(json.dumps({'type': 'result', 'subtype': 'error_during_execution', 'is_error': True, 'result': f'No message found with message.uuid of: {at}'}), flush=True)
            sys.exit(1)
        with open(os.path.join(CONVERSATIONS, session + '.jsonl'), 'w') as f:
            f.writelines(json.dumps(e) + '\n' for e in kept)
    chain_end = (entries(session) or [{}])[-1].get('uuid')


def say(line):
    global chain_end
    if line.get('type') in ('user', 'assistant') and 'uuid' not in line:   # each entry of its conversation has one, as Claude Code's do
        import uuid
        line = {**line, 'uuid': str(uuid.uuid4())}
        if CONVERSATIONS and not remembering and line.get('parent_tool_use_id') is None:
            entry = {'type': line['type'], 'uuid': line['uuid'], 'parentUuid': chain_end, 'sessionId': session, 'message': line['message']}
            with open(os.path.join(CONVERSATIONS, session + '.jsonl'), 'a') as f:
                f.write(json.dumps(entry) + '\n')
            chain_end = line['uuid']
    print(json.dumps(line), flush=True)


inbox, waiting = queue.Queue(), []   # what comes on stdin, a line each (None at its end); messages come during a step, not yet taken in


def reading():
    for line in sys.stdin:
        inbox.put(json.loads(line))
    inbox.put(None)


def answer():
    """The answer to the control request just made; a message that comes first waits for the step's end."""
    while (line := inbox.get())['type'] != 'control_response':
        waiting.append(line)
    return line['response']['response']


def take_in():
    """The messages that came during the step, echoed as they're taken in; their text."""
    texts = []
    while waiting:
        message = waiting.pop(0)
        say({**message, 'isReplay': True, 'session_id': session})
        texts.append(' '.join(b['text'] for b in message['message']['content'] if b['type'] == 'text'))
    return texts


def gateway():
    headers = dict(h.split(': ', 1) for h in os.environ.get('ANTHROPIC_CUSTOM_HEADERS', '').split('\n') if h)
    body = json.dumps({'model': 'fake', 'messages': [{'role': 'user', 'content': 'hi'}]}).encode()
    request = urllib.request.Request(os.environ['ANTHROPIC_BASE_URL'] + '/v1/messages', data=body,
                                     headers={**headers, 'x-claude-code-session-id': session, 'content-type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status
    except Exception as e:
        return repr(e)


def outside():
    """Whether a write next to the working directory, outside it, failed."""
    try:
        with open(os.path.join(os.path.dirname(os.getcwd()), 'claude-outside'), 'w') as f:
            f.write('out')
        return False
    except OSError:
        return True


def mcp(server, method, params, notify=False):
    """A JSON-RPC message to an HTTP MCP server, as Claude Code sends one: its result, or for a
    notification the HTTP status."""
    message = {'jsonrpc': '2.0', 'method': method, 'params': params, **({} if notify else {'id': 1})}
    request = urllib.request.Request(server['url'], data=json.dumps(message).encode(),
                                     headers={**server.get('headers', {}), 'content-type': 'application/json', 'accept': 'application/json, text/event-stream'})
    with urllib.request.urlopen(request, timeout=10) as r:
        return r.status if notify else json.loads(r.read())['result']


LIMITS = {'status': 'allowed', 'unifiedWindows': {'five_hour': {'utilization': 0.26, 'resetsAt': 1792970400}, 'seven_day': {'utilization': 0.07, 'resetsAt': 1793300400}}}


def start(prompt):
    """A request starts, its prompt `prompt` tokens (most of them read from the cache): its reply's id."""
    global reply_id
    reply_id = f'msg_{time.monotonic_ns()}'
    say({'type': 'stream_event', 'event': {'type': 'message_start', 'message': {'id': reply_id, 'usage': {'input_tokens': 2, 'cache_read_input_tokens': prompt - 2}}}, 'parent_tool_use_id': None})


def streamed(i, block, pieces):
    """Block `i` of the reply, streamed in `pieces` (text, reasoning, or a call's input JSON), then given whole."""
    start = {'tool_use': {'input': {}}, 'thinking': {'thinking': '', 'signature': ''}}.get(block['type'], {'text': ''})
    say({'type': 'stream_event', 'event': {'type': 'content_block_start', 'index': i, 'content_block': {**block, **start}}, 'parent_tool_use_id': None})
    for piece in pieces:
        delta = {'tool_use': {'type': 'input_json_delta', 'partial_json': piece}, 'thinking': {'type': 'thinking_delta', 'thinking': piece}}.get(block['type'], {'type': 'text_delta', 'text': piece})
        say({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': i, 'delta': delta}, 'parent_tool_use_id': None})
    say({'type': 'assistant', 'message': {'id': reply_id, 'role': 'assistant', 'content': [block]}, 'parent_tool_use_id': None, 'session_id': session})
    say({'type': 'stream_event', 'event': {'type': 'content_block_stop', 'index': i}, 'parent_tool_use_id': None})


def request(messages):
    """What a request of the whole conversation got back through ANTHROPIC_BASE_URL: the reply's
    blocks and its prompt's usage, as the stream gave them; the request recorded."""
    headers = dict(h.split(': ', 1) for h in os.environ.get('ANTHROPIC_CUSTOM_HEADERS', '').split('\n') if h)
    blocks = messages[-1]['content'] if isinstance(messages[-1]['content'], list) else [{'type': 'text', 'text': messages[-1]['content']}]   # a string's, made a block, as Claude Code does
    last = {**messages[-1], 'content': [*blocks[:-1], {**blocks[-1], 'cache_control': {'type': 'ephemeral'}}]}
    body = {'model': args[args.index('--model') + 1], 'max_tokens': 32000, 'stream': True, 'thinking': {'type': 'adaptive'},
            'system': [{'type': 'text', 'text': 'You are a fake of Claude Code.', 'cache_control': {'type': 'ephemeral'}}],
            'tools': [{'name': 'Bash', 'description': 'Runs a command.', 'input_schema': {'type': 'object', 'properties': {'command': {'type': 'string'}}}}],
            'messages': [*messages[:-1], last]}
    sent = time.time()
    posted = urllib.request.Request(os.environ['ANTHROPIC_BASE_URL'] + '/v1/messages?beta=true', data=json.dumps(body).encode(),
                                    headers={**headers, 'x-claude-code-session-id': session, 'content-type': 'application/json'})
    blocks, usage = [], {}
    with urllib.request.urlopen(posted, timeout=60) as r:
        for line in r:
            if not line.startswith(b'data:'):
                continue
            event = json.loads(line[5:])
            if event['type'] == 'message_start':
                usage = event['message']['usage']
            elif event['type'] == 'content_block_start':
                blocks.append(event['content_block'])
            elif event['type'] == 'content_block_delta':
                delta, block = event['delta'], blocks[-1]
                if delta['type'] == 'text_delta':
                    block['text'] += delta['text']
                elif delta['type'] == 'thinking_delta':
                    block['thinking'] += delta['thinking']
                elif delta['type'] == 'signature_delta':
                    block['signature'] += delta['signature']
                elif delta['type'] == 'input_json_delta':
                    block['json'] = block.get('json', '') + delta['partial_json']
    for block in blocks:
        if 'json' in block:
            block['input'] = json.loads(block.pop('json'))
    with open('claude-requests.jsonl', 'a') as requests:
        requests.write(json.dumps({'body': body, 'sent': sent, 'answered': time.time()}) + '\n')
    return blocks, usage


def converse():
    """Turns on what comes on stdin, each through the gateway, as Claude Code takes them."""
    kept = f'claude-conversation-{session}.json'
    messages = json.loads(open(kept).read()) if os.path.exists(kept) else []
    while (message := waiting.pop(0) if waiting else inbox.get()) is not None:
        say({**message, 'isReplay': True, 'session_id': session})
        text = ' '.join(b['text'] for b in message['message']['content'] if b['type'] == 'text')
        if messages:
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text': text}]})
        else:   # as Claude Code begins a session: reminders, what the user said, then where it runs
            messages += [{'role': 'user', 'content': [{'type': 'text', 'text': '<system-reminder>\nToday is a fake day.\n</system-reminder>'}, {'type': 'text', 'text': text}]},
                         {'role': 'system', 'content': '# Environment\nYou run in a fake.'}]
        while True:
            blocks, usage = request(messages)
            prompt = usage.get('input_tokens', 0) + usage.get('cache_read_input_tokens', 0) + usage.get('cache_creation_input_tokens', 0)
            start(prompt)
            for i, block in enumerate(blocks):
                streamed(i, block, [json.dumps(block['input']) if block['type'] == 'tool_use' else block[block['type']]])
            messages.append({'role': 'assistant', 'content': blocks})
            calls = [b for b in blocks if b['type'] == 'tool_use']
            if not calls:
                break
            results = []
            for call in calls:
                command = call['input']['command']
                if command.startswith('wait'):   # one Claude Code runs without asking, which lasts till a message comes (or 10 s)
                    try:
                        waiting.append(inbox.get(timeout=10)) if not waiting else None
                    except queue.Empty:
                        pass
                    allowed = True
                else:
                    say({'type': 'control_request', 'request_id': f'ask-{call["id"]}', 'request': {'subtype': 'can_use_tool', 'tool_name': call['name'], 'input': call['input'], 'tool_use_id': call['id']}})
                    allowed = answer()['behavior'] == 'allow'
                output = ' '.join(['output'] * 1500) if 'big' in command else ''   # a call whose result fills the context
                results.append({'tool_use_id': call['id'], 'type': 'tool_result', 'content': f'ran {command} {output}'.strip() if allowed else 'denied'})
                say({'type': 'user', 'message': {'role': 'user', 'content': [results[-1]]}, 'parent_tool_use_id': None, 'session_id': session})
            messages.append({'role': 'user', 'content': results})
            for text in take_in():   # what was said meanwhile, as Claude Code tells it after the results
                messages.append({'role': 'system', 'content': f'The user sent a new message while you were working:\n{text}'})
        with open(kept, 'w') as f:
            f.write(json.dumps(messages))
        said = ''.join(b.get('text', '') for b in blocks)
        say({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': said, 'session_id': session, 'total_cost_usd': 0.01,
             'usage': {'input_tokens': 10, 'cache_read_input_tokens': 5, 'cache_creation_input_tokens': 0, 'output_tokens': 7}})


threading.Thread(target=reading, daemon=True).start()
if remembering:
    initialize = inbox.get()
    say({'type': 'control_response', 'response': {'subtype': 'success', 'request_id': initialize['request_id'], 'response': {}}})
    transcript = inbox.get()['message']['content'][0]['text']
    say({'type': 'rate_limit_event', 'rate_limit_info': LIMITS, 'session_id': session})
    with open('claude-memories.jsonl', 'a') as runs:
        runs.write(json.dumps({'args': args, 'max_tokens': os.environ.get('CLAUDE_CODE_MAX_OUTPUT_TOKENS'), 'transcript': transcript, 'at': time.time(), 'gateway': gateway()}) + '\n')
    memory = f'I remember {transcript.count(chr(10) + "[user]")} parts the user said.'
    blocks = [{'type': 'thinking', 'thinking': 'Let me recall.', 'signature': 'c2ln'}, {'type': 'text', 'text': memory}]
    if '--include-partial-messages' in args:                     # its stream, each block whole after its pieces
        start(300)
        for i, block in enumerate(blocks):
            said = block.get('thinking', block.get('text'))
            streamed(i, block, [said[:len(said) // 2], said[len(said) // 2:]])
    else:
        for block in blocks:
            say({'type': 'assistant', 'message': {'id': 'msg_memory', 'role': 'assistant', 'content': [block]}, 'parent_tool_use_id': None, 'session_id': session})
    say({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': memory, 'stop_reason': 'end_turn', 'session_id': session, 'total_cost_usd': 0.002,
         'usage': {'input_tokens': 300, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0, 'output_tokens': 20}})
    while inbox.get() is not None:
        pass
    sys.exit()
with open('claude-runs.jsonl', 'a') as runs:
    runs.write(json.dumps({'args': args, 'outside_failed': outside(), 'gateway': None if conversing else gateway(), 'compact': os.environ.get('DISABLE_COMPACT'), 'blocking': os.environ.get('CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE')}) + '\n')
initialize = inbox.get()
say({'type': 'control_response', 'response': {'subtype': 'success', 'request_id': initialize['request_id'], 'response': {}}})
say({'type': 'system', 'subtype': 'init', 'session_id': session, 'claude_code_version': 'fake', 'tools': ['Bash', 'Write']})
if conversing:
    converse()
    sys.exit()
while (message := waiting.pop(0) if waiting else inbox.get()) is not None:
    waiting.insert(0, message)
    text = take_in()[0]
    say({'type': 'rate_limit_event', 'rate_limit_info': LIMITS, 'session_id': session})
    start(1000)
    if text.startswith('call '):
        tool = text.split()[1]
        streamed(0, {'type': 'text', 'text': 'Calling.'}, ['Call', 'ing.'])
        call = {'type': 'tool_use', 'id': 'toolu_1', 'name': tool, 'input': {'file_path': 'x.txt'}}
        streamed(1, call, ['{"file_path":', ' "x.txt"}'])
        say({'type': 'control_request', 'request_id': 'ask-1', 'request': {'subtype': 'can_use_tool', 'tool_name': tool, 'input': call['input'], 'tool_use_id': 'toolu_1'}})
        decided = answer()
        allowed = decided['behavior'] == 'allow'
        result = {'tool_use_id': 'toolu_1', 'type': 'tool_result', 'content': 'did it' if allowed else decided['message'], 'is_error': not allowed}
        say({'type': 'user', 'message': {'role': 'user', 'content': [result]}, 'parent_tool_use_id': None, 'session_id': session})
        start(1200)   # after a call's result, the next request's prompt holds it
        streamed(0, {'type': 'text', 'text': 'It ran.' if allowed else 'Not allowed.'}, ['It ran.' if allowed else 'Not allowed.'])
        said = 'done'
    elif text.startswith('delegate '):
        tool = text.split()[1]
        streamed(0, {'type': 'text', 'text': 'Delegating.'}, ['Delegating.'])
        streamed(1, {'type': 'tool_use', 'id': 'toolu_agent', 'name': 'Agent', 'input': {'prompt': 'touch sub'}}, ['{"prompt": "touch sub"}'])
        sub = {'type': 'tool_use', 'id': 'toolu_sub', 'name': tool, 'input': {'command': 'touch sub'}}
        say({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'SUBAGENT'}}, 'parent_tool_use_id': 'toolu_agent'})
        say({'type': 'assistant', 'message': {'id': 'msg_sub', 'role': 'assistant', 'content': [sub]}, 'parent_tool_use_id': 'toolu_agent', 'session_id': session})
        say({'type': 'control_request', 'request_id': 'ask-sub', 'request': {'subtype': 'can_use_tool', 'tool_name': tool, 'input': sub['input'], 'tool_use_id': 'toolu_sub', 'agent_id': 'agent-1'}})
        allowed = answer()['behavior'] == 'allow'
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_sub', 'type': 'tool_result', 'content': 'ok'}]}, 'parent_tool_use_id': 'toolu_agent', 'session_id': session})
        done = 'The subagent did it.' if allowed else 'The subagent was denied.'
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_agent', 'type': 'tool_result', 'content': done}]}, 'parent_tool_use_id': None, 'session_id': session})
        start(1200)   # after a call's result, the next request's prompt holds it
        streamed(0, {'type': 'text', 'text': done}, [done])
        said = 'done'
    elif text == 'wait':
        streamed(0, {'type': 'text', 'text': 'Working.'}, ['Working.'])
        streamed(1, {'type': 'tool_use', 'id': 'toolu_wait', 'name': 'Bash', 'input': {'command': 'sleep'}}, ['{"command": "sleep"}'])
        try:
            if not waiting:
                waiting.append(inbox.get(timeout=10))
        except queue.Empty:
            pass
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_wait', 'type': 'tool_result', 'content': 'slept'}]}, 'parent_tool_use_id': None, 'session_id': session})
        extra = take_in()
        start(1200)   # after a call's result, the next request's prompt holds it
        said = f'Also: {" ".join(extra)}.' if extra else 'Nothing more.'
        streamed(0, {'type': 'text', 'text': said}, [said])
    elif text == 'question':
        questions = [{'question': 'What is your favorite color?', 'header': 'Color', 'options': [{'label': 'Red', 'description': 'Warm'}, {'label': 'Blue', 'description': 'Cool'}], 'multiSelect': False},
                     {'question': 'Which pets do you like?', 'header': 'Pets', 'options': [{'label': 'Cats', 'description': 'Cats'}, {'label': 'Dogs', 'description': 'Dogs'}], 'multiSelect': True}]
        asked = {'type': 'tool_use', 'id': 'toolu_q', 'name': 'AskUserQuestion', 'input': {'questions': questions}}
        streamed(0, asked, [json.dumps({'questions': questions})])
        say({'type': 'control_request', 'request_id': 'ask-q', 'request': {'subtype': 'can_use_tool', 'tool_name': 'AskUserQuestion', 'input': asked['input'], 'tool_use_id': 'toolu_q'}})
        decided = answer()
        if decided['behavior'] == 'allow':
            given = decided['updatedInput']
            notes = lambda q: f" notes: {given['annotations'][q]['notes']}" if q in given.get('annotations', {}) else ''
            parts = [f'"{q}"="{a}"{notes(q)}' for q, a in given.get('answers', {}).items()]
            content, failed = ('The user answered: ' + ', '.join(parts)) if parts else 'The user did not answer the questions.', False
        else:
            content, failed = decided['message'], True
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_q', 'type': 'tool_result', 'content': content, 'is_error': failed}]}, 'parent_tool_use_id': None, 'session_id': session})
        start(1200)
        said = f'Heard: {content}'
        streamed(0, {'type': 'text', 'text': said}, [said])
    elif text == 'linger':
        say({'type': 'stream_event', 'event': {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}, 'parent_tool_use_id': None})
        say({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Lingering'}}, 'parent_tool_use_id': None})
        time.sleep(1.5)
        say({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': ' done.'}}, 'parent_tool_use_id': None})
        say({'type': 'assistant', 'message': {'id': reply_id, 'role': 'assistant', 'content': [{'type': 'text', 'text': 'Lingering done.'}]}, 'parent_tool_use_id': None, 'session_id': session})
        said = 'lingered'
    elif text.startswith('post '):
        _, channel, said_there = text.split(' ', 2)
        configs = [json.loads(a) for a in args[args.index('--mcp-config') + 1:] if a.startswith('{')]
        server = next(c['mcpServers']['connectome'] for c in configs if 'connectome' in c.get('mcpServers', {}))
        mcp(server, 'initialize', {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'fake', 'version': '0'}})
        initialized = mcp(server, 'notifications/initialized', {}, notify=True)
        listed = [t['name'] for t in mcp(server, 'tools/list', {})['tools']]
        name, given = 'mcp__connectome__message_channel', {'channel': channel, 'text': said_there}
        streamed(0, {'type': 'tool_use', 'id': 'toolu_post', 'name': name, 'input': given}, [json.dumps(given)])
        allowed_ = '--allowedTools' in args and name in args[args.index('--allowedTools') + 1].split(',')
        if not allowed_:
            say({'type': 'control_request', 'request_id': 'ask-post', 'request': {'subtype': 'can_use_tool', 'tool_name': name, 'input': given, 'tool_use_id': 'toolu_post'}})
            allowed_ = answer()['behavior'] == 'allow'
        result = mcp(server, 'tools/call', {'name': 'message_channel', 'arguments': given}) if allowed_ else {'content': [{'type': 'text', 'text': 'denied'}], 'isError': True}
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_post', 'type': 'tool_result', 'content': result['content'], 'is_error': result.get('isError', False)}]},
             'parent_tool_use_id': None, 'session_id': session})
        start(1200)
        said = f'Listed {listed}, initialized {initialized}.'
        streamed(0, {'type': 'text', 'text': said}, [said])
    elif text.startswith('shell '):
        given = {'command': text[len('shell '):]}
        streamed(0, {'type': 'tool_use', 'id': 'toolu_sh', 'name': 'Bash', 'input': given}, [json.dumps(given)])
        say({'type': 'control_request', 'request_id': 'ask-sh', 'request': {'subtype': 'can_use_tool', 'tool_name': 'Bash', 'input': given, 'tool_use_id': 'toolu_sh'}})
        decided = answer()
        allowed = decided['behavior'] == 'allow'
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_sh', 'type': 'tool_result', 'content': 'ran' if allowed else decided['message'], 'is_error': not allowed}]},
             'parent_tool_use_id': None, 'session_id': session})
        start(1200)
        said = 'Ran.' if allowed else f'Denied: {decided["message"]}'
        streamed(0, {'type': 'text', 'text': said}, [said])
    elif text == 'background':
        task = {'task_id': 'a1', 'task_type': 'local_agent', 'subagent_type': 'general-purpose', 'description': 'Reply PONG'}
        streamed(0, {'type': 'tool_use', 'id': 'toolu_bg', 'name': 'Agent', 'input': {'prompt': 'say PONG', 'run_in_background': True}}, ['{"prompt": "say PONG", "run_in_background": true}'])
        say({'type': 'system', 'subtype': 'background_tasks_changed', 'tasks': [task], 'session_id': session})
        say({'type': 'system', 'subtype': 'task_started', 'task_id': 'a1', 'tool_use_id': 'toolu_bg', 'is_backgrounded': True, 'session_id': session})
        say({'type': 'user', 'message': {'role': 'user', 'content': [{'tool_use_id': 'toolu_bg', 'type': 'tool_result', 'content': [{'type': 'text', 'text': 'Async agent launched successfully.'}]}]},
             'parent_tool_use_id': None, 'session_id': session})
        start(1200)
        streamed(0, {'type': 'text', 'text': 'Launched.'}, ['Launched.'])
        say({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'Launched.', 'session_id': session, 'total_cost_usd': 0.01,
             'usage': {'input_tokens': 10, 'cache_read_input_tokens': 5, 'cache_creation_input_tokens': 0, 'output_tokens': 7}})
        time.sleep(1.5)
        say({'type': 'system', 'subtype': 'task_notification', 'task_id': 'a1', 'tool_use_id': 'toolu_bg', 'status': 'completed', 'session_id': session})
        say({'type': 'system', 'subtype': 'background_tasks_changed', 'tasks': [], 'session_id': session})
        say({'type': 'system', 'subtype': 'init', 'session_id': session, 'claude_code_version': 'fake', 'tools': ['Bash', 'Write']})
        start(1300)
        said = 'Got PONG.'
        streamed(0, {'type': 'text', 'text': said}, [said])
    elif text == 'hang':
        streamed(0, {'type': 'text', 'text': 'Working'}, ['Working'])
        time.sleep(60)
        said = 'woke'
    else:
        streamed(0, {'type': 'text', 'text': f'You said: {text}'}, ['You said: ', text])
        said = text
    say({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': said, 'session_id': session, 'total_cost_usd': 0.01,
         'usage': {'input_tokens': 10, 'cache_read_input_tokens': 5, 'cache_creation_input_tokens': 0, 'output_tokens': 7}})
