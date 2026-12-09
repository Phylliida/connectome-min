
@dataclass(frozen=True)
class Memory:
    id: MessageID # each layer has ids counting up from zero
    children_ids: List[MessageID]
    children_levels: List[int] # 0 is messages, 1 is first memory layer

# gets id of first message not in the tail
# returns None if the tail takes up all messages
def get_first_tail_message_id(session_path, tail_tokens):
    tail = 0
    for message in session_messages_json(session_path).backwards():
        tail += estimate_message_tokens(message)
        if tail > tail_tokens: return message.id
    return FIRST_MESSAGE_ID

# returns head_messages, head_formation_done
def get_head_messages(session_path, head_tokens):
    head_messages = []
    head = 0
    for message in session_messages_json(session_path).iter():
        head += estimate_message_tokens(message, adaptive=False) # don't do adaptive for head so it is consistent'
        head_messages.append(message)
        if head > head_tokens:
            break
    return head_messages, head > head_tokens

MARKER = (
    'System: You will soon form a new memory, get ready. The messages that follow are the slice of '
    'recent experience you are about to compress. After them, write the memory in your own voice.'
)
INSTRUCTION = (
    'Write the memory of events since the most recent memory system notification. Speak in the '
    'first person from your own perspective. Preserve concrete details — file paths, exact values, '
    "decisions, unresolved questions, the user's active asks. Target ~{target} tokens. Output only the "
    'memory body — no preamble, no section headers unless they help preservation, no '
    'meta-commentary about summarizing. Memorize only what actually happened in that slice: if it '
    'holds little beyond routine system traffic (heartbeats, empty turns, failure notices), a short '
    'memory saying so is correct — do not pad it by re-narrating events you already remember from '
    'earlier as if they had just happened again.'
)
QUIET = (
    '(A quiet stretch: {n} messages of routine system traffic — heartbeats, empty turns, notices. '
    'Nothing happened worth remembering.)'
)


def form_L1_memory(messages: List[Message], head: List[Message])
    messages = []


# over a 100k context all L1's first is $58.61 vs $16.55 for merge first for Opus 5.5 (similar gains for other models), so we merge first
def form_memories(session_path, head_tokens: int, tail_tokens: int):
    l1_memory_generator = form_L1_memories(session_path, head_tokens=head_tokens, tail_tokens=tail_tokens)
    while True:
        # over a 100k context all L1's first is $58.61 vs $16.55 for merge first for Opus 5.5 (similar gains for other models), so we merge first
        for higher_level_memory in form_LN_memories(session_path, head_tokens=head_tokens, tail_tokens=tail_tokens):
            pass
        try:
            _ = next(l1_memory_generator, None)
        except StopIteration:
            break
''''
16------------------------------
13-------------------------
10-------------------
7--------------
4--------
1--2--3--5--6--8--9--11-12-14-15-
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa

This is not good because one memory basically contains entire context, it might work but seems not ideal

vs
40----------------------------------------------------
13----------------26----------------39----------------
4-----8-----12----17----21----25----30----34----38----
1-2-3-5-6-7-9-101114151618192022232427282931323335363741
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa

This is mostly good, however consider

f-------------------------------
e---------------e---------------e---------------
d-------d-------d-------d-------d-------d-------d-------
c---c---c---c---c---c---c---c---c---c---c---c---c---c---c---
b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa

This has 6 layers and worst case 6 memories in context none of which can be merged

For N layers you can have (and will eventually have) N memories in context none of which can be merged, meaning memory context can grow unbounded and eventually exhaust context

consider this alternative (only allowed to merge from stuff 1 or 2 layers below)

67----------------------------------------------------------------------------------------------------
41-------------------------------------------------------------
25-------------------------------------                        66-------------------------------------92-------------------------------------
15----------------------               40----------------------56----------------------               82----------------------
9--------------         24-------------34-------------         50-------------         65-------------76-------------         91-------------
5--------      14-------20-------      30-------      39-------46-------      55-------61-------      72-------      81-------87-------      97-------
3-----   8-----12----   18----   23----28----   33----37----   44----   49----53----   59----   64----70----   75----79----   85----   90----95----
1--2--4--6--7--10-11-13-16-17-19-21-22-26-27-29-31-32-35-36-38-42-43-45-47-48-51-52-54-57-58-60-62-63-68-69-71-73-74-77-78-80-83-84-86-88-89-93-94-96-98-99-

unfortunately it still grows unbounded without limit, just takes longer before it reaches that for 1 or 2 or 3 layers below it still grows without limit

81-------------------------------------------------------------------------------------------------------------------------
55----------------------------------------------------------------------------------
37-------------------------------------------------------
25-------------------------------------                                             80-------------------------------------
17-------------------------                              54-------------------------72-------------------------            98-------------------------
11----------------                     36----------------48----------------         66----------------                     92----------------
7-----------               24----------32----------      44----------               62----------               79----------88----------
5--------         16-------22-------   30-------         42-------         53-------60-------         71-------77-------   86-------         97-------
3-----      10----14----   20----      28----      35----40----      47----51----   58----      65----69----   75----      84----      91----95----
1--2--4--6--8--9--12-13-15-18-19-21-23-26-27-29-31-33-34-38-39-41-43-45-46-49-50-52-56-57-59-61-63-64-67-68-70-73-74-76-78-82-83-85-87-89-90-93-94-96-99-


This is a problem for any rule of the form "only merge with 1 or 2 or ... or k layers below" for any fixed k.

One option is to simply look at all memories that we have that are unmerged, and merge 3 neighboring ones at random until our total memory size is at target.

This works, but it seems unsatisfying. The reason is because it can merge something that is accumulated thousands of memories with something that has 2 memories, we'd like to somehow favor merging the neighbors that contain the least amount of content between them to maximize the amount of information preserved.

Unfortunately this does not work and at long contexts becomes a sort of rolling context:

--- drawing, ties go to the oldest
                                                                                                                                       94-------------------
                                                                                                                     80----------------92----------------
                                                                                 82-------------------68-------------78-------------   90-------------
96----------------------                        60-------------70----------------         58----------66----------   76----------      88----------
34----------40----------46----------52----------      32-------38-------44-------50-------56-------   64-------      74-------         86-------
12----14----16----18----20----22----24----26----28----30----   36----   42----   48----   54----      62----         72----            84----               98----
1--2--3--4--5--6--7--8--9--10-11-13-15-17-19-21-23-25-27-29-31-33-35-37-39-41-43-45-47-49-51-53-55-57-59-61-63-65-67-69-71-73-75-77-79-81-83-85-87-89-91-93-95-97-99-'


--- drawing, ties go to the newest
                                                                                                                                    94----------------------
                                                                                                               78-------------------92-------------------
                                                                                                               76----------------   90----------------
                                                   80-------------------96----------------------64-------------74-------------      88-------------
66-------------                                             38----------46----------54----------62----------   72----------         86----------
32-------      56----------48----------40----------30-------36-------   44-------   52-------   60-------      70-------            84-------
   26----22----18----14----12----16----20----24----28----   34----      42----      50----      58----         68----               82----                  98----
1--2--3--4--5--6--7--8--9--10-11-13-15-17-19-21-23-25-27-29-31-33-35-37-39-41-43-45-47-49-51-53-55-57-59-61-63-65-67-69-71-73-75-77-79-81-83-85-87-89-91-93-95-97-99-

The fail case is that eventually all existing memories have, say, hundreds of thousands of tokens worth in them. Except the most recent one. So I add 2 L1 memories, they merge together, then I add another L1 memory, they merge into that one, I add another and it merges, and we just have this mega memory that merges with them until they finally reach the threshold, at which point another mega memory forms (for longer this time)

For a more clear picture see the giant triangles at the end, which is not how a healthy memory tree should look.

memory-tree-images/smallest-pair-ties-oldest-to-3000.png
memory-tree-images/smallest-pair-ties-newest-to-3000.png




# consider having n memories availbe to compress
# if we start from left and work our way to right,
# that is cheapest
# what is worst case?
# alternate summarize earliest than lastest then earliest than latest etc.
# that invalidates cache and needs to prefill latest again
# so while just summarizing ealiest is best for prefill, it's not good for cramming lots of info into one memory'
# yea todo: there's some cleverness here but we can abstract that into get_next_memory'
'''

def get_memory_size(memory):
    return # todo, size in tokens

def memory_cost(score, re_prefill_tokens):
    return score

def get_next_LN_memory(memories, memories_per_chunk):
    most_recent_memory = memories.last()
    topmost_ids = most_recent_memory.topmost_ids
    cache_index = topmost_ids.index(most_recent_memory.id)
    topmost_scores, topmost_sizes = [], []
    for id in topmost_ids:
        memory = memories.get("id", id)
        topmost_scores.append(memory.score)
        topmost_sizes.append(memory.size)
    total_memory_size = sum(topmost_sizes)
    # score can be anything, in our case it is total size of summarized context weighed by age (newer is higher)
    memory_scores = [sum(topmost_scores[i:i+memories_per_chunk]) for i in range(len(topmost_scores))]
    # we need to prefill stuff after cache_index
    memory_reprefill_costs = [sum(topmost_sizes[i+memories_per_chunk:]) for i in range(len(topmost_sizes))]
    # todo: try to tradeoff between this and not having to pay for prefill
    min_score_i = min(range(len(scores_arr), key=lambda i: scores_arr[i]))
    prev_memory_ids = topmost_ids[:min_score_i]
    memory_ids_to_group = topmost_ids[min_score_i:min_score_i+memories_per_chunk]
    return prev_memory_ids, memory_ids_to_group, total_memory_size


# assume we have infinite extra L0 to compress memory
# in that case what is choice of compacts that minimize cost and also score?
# consider an algorithm that only cares about prefill
# and an algorithm that only cares about score
# we can interpolate between those two via some p
# that is "how much we care about prefill cost vs memory quality"
# basically consider:
# the next L0 memory (the only L0 memory we can form rn since laters depend on it)
# the set of all LN memories we could form
# we also assume we always want memory below some context size C
# forming a new L0 memory will always increase context size
# so we can set max new L0 memory size to some M
# and then we can only form new L0 once we've compressed memories to size C-M
# would we rather have memories continue to form bouncing right above and below C?
# probably not, as it would often go over C
# instead we let memories grow until they go over CMax
# then they form until down to CMin
# so assume L0 keep forming until we reach CMax
#    this might be wrong assumption bc it's worse for kv cache, but assume
#    it is fairly cheap as far as KVCache since each L0 uses entire kv cache of previous L0'
# at that point we need to compress memories until CMin
# we won't be growing memories anymore so it is just compact
# i.e. just LN memories
# our current KV cache is all the memories
# so we want to pick set of compressions that should get us below and use minimal cost
# there's the cost of KV cache and also the cost of tokens
# we can compute both of those directly to get cost estimate
# consider every memory as a node
# is greedy strategy optimal?
# well, we just compress first one always, this is good *until* we need to make new L0 at which point we have to re-prefill everything
# in fact we should assume the end action after all our compresses is a new L0 always
# but that's weird cause it's like only applied towards the end
# consider A -> B -> C
#


def form_LN_memories(session_path, head_tokens: int, tail_tokens: int, memories_per_chunk: int):
    memories = session_memories(session_path)
    next_memory_prefix_ids, next_memory_ids, current_memory_size = get_next_LN_memory(memories, memories_per_chunk=memories_per_chunk)

    most_recent_memory = memories.last()


    for i in range(len(topmost_ids)):
        score = topmost_scores
        for k in range(i, i+memories_per_chunk):




    highest_level = session_highest_level(session_path)
    memory_layers = [session_memories_json(session_path, level=i) for i in range(1, highest_level+1)]
    # we can reach a ◣ shaped memory hierarchy where every layer has, say, 2 memories and no new memories can form, eventually this exhausts context
    # to prevent this we need to allow higher level ones to grab from lower levels


def memory_iter(session_path):
    # the operations that we need are:
    # 1) See the topmost layer of the memory stack
    # 2) Fetch memory by id
    # 3) See the rightmost L1 memory (just for seeing most recent head chunk)

    # if all memories go into the same file, most recent next
    # then we can just traverse back until we encounter one that's covered by existing ones?'


    # by having a file for each memory layer,
    # we can quickly

def form_L1_memory(session_path, head_tokens: int, tail_tokens: int)
    # form level 0 memories
    messages = session_messages_json(session_path)
    topmost_memories, first_head_chunk_id = session_memories_json(session_path, level=1)
    head, head_formation_done = get_head_messages(session_path, head_tokens=head_tokens) # need a head to ground identity otherwise model slips into hallucinated memories as outputs
    if not head_formation_done: return # head still forming, wait until it is done
    first_tail_message_id = get_first_tail_message_id(session_path, tail_tokens=tail_tokens) # need a tail to give model continuity

    most_recent_chunk = l1_memories.last()
    remaining_messages = next(messages.iter_at(key="id", value=most_recent_chunk.children_ids[-1])) if most_recent_chunk else next(messages.iter_at(key="id", value=last_message_in_head_id)) # start after most recent chunk or after head if no chunks yet

    def ready_for_memory(messages: List[Message]):
        token_count = sum(map(estimate_message_tokens, messages)) # could be made slightly more efficient by running sum as we grow accumulated but not worth
        last_is_tool_call = messages[-1].content[-1].kind == BlockKind.TOOL_USE # works because we guarantee one or more in content always
        return token_count >= CHUNK_TOKENS and not last_is_tool_use

    accumulated_messages = []
    for message in remaining_messages:
        if message.id >= first_tail_message_id: break # we are in tail, bail (this works because message ids count up)
        accumulated_messages.append(message)
        if ready_for_memory(accumulated_messages):
            memory = form_memory(accumulated_messages, head=head)
            yield memory
            accumulated_messages = []
    # leftover accumulated messages aren't yet ready for memory, they can wait until later calls

