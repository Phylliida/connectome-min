# Fold strategies: which memories merge

A study from 2026-11-08 of the rule that decides which memories merge into a higher memory, and so what a folded
context can show. Every rule here runs in the same merge-first loop: after each new L1 memory, merge as long as the
rule finds something to merge, then wait for the next L1. The rules differ only in which neighbouring run of
topmost memories they merge, and when.

The study went in stages, each adding a requirement:

1. Don't build a rolling summary, where one memory keeps absorbing the newest ones.
2. Keep the number of topmost memories bounded.
3. Be cheap once prompt caching is counted.
4. Fit the formation model: memories form in the background, and the context changes only at a fold.
5. **Never overflow the context**, at any session length. A bound on the *count* of memories isn't enough; it has
   to be a bound on their *tokens*.
6. Memories grow with their level (first 1k per level without end, then 1.5k per level up to a 15k plateau).

Under the last model, **the budget tree** is the rule that meets every requirement. With a 45k memory budget (fold
trigger 92k) it guarantees the bound at any session length.

All code is in this folder, and every number below comes from it. Images are in
[`../memory-tree-images`](../memory-tree-images). [How to run the scripts](#the-scripts) is at the end.

- [The model](#the-model)
- [How rules are measured](#how-rules-are-measured)
- [Stage 1: tree shape](#stage-1-tree-shape)
- [Stage 2: cost with caching](#stage-2-cost-with-caching)
- [Stage 3: background formation and folds](#stage-3-background-formation-and-folds)
- [Stage 4: never overflow](#stage-4-never-overflow)
- [Stage 5: real model speeds](#stage-5-real-model-speeds)
- [Stage 6: mergyness, and rules that maximize it](#stage-6-mergyness-and-rules-that-maximize-it)
- [Stage 7: memories that grow with their level](#stage-7-memories-that-grow-with-their-level)
- [Conclusion and open questions](#conclusion-and-open-questions)
- [Ideas not tested](#ideas-not-tested)
- [Appendix: finding the topmost memories](#appendix-finding-the-topmost-memories)
- [The scripts](#the-scripts)

## The model

| Setting | Value |
|---|---|
| Chunk | 15k tokens of conversation (6 turns of 2.5k) |
| L1 memory | about 2k tokens (normal, sd 400, at least 300) |
| Head, kept raw | 10k (4 turns) |
| Raw tail | 20k (8 turns) |
| Tools and system prompt | 2k |
| Fold | past 90k, down to 65k (later 92k, once the memory budget is 45k) |
| Merge request | head, then the memories before the group as recall pairs (each memory + 10), then what the group covers one level down (an L1's raw chunk, a higher memory's children), then a 150-token instruction |
| Session lengths | 100M tokens = 6,667 chunks; 1B = 66,667; 10B = 666,670 |

Unless a rule says otherwise, a merge takes at least 3 memories holding at least 15k tokens.

"Topmost memories" are those no merge has taken yet: what the most folded context would show. The **id walk** is a
way to find them in `memories.jsonl` by following ids (see the [appendix](#appendix-finding-the-topmost-memories)); it
works only if every merge ends at the newest memory.

## How rules are measured

- **Rewrites:** how many times a chunk has been summarized again, i.e. its depth in the tree. Worst and mean.
- **Topmost tokens:** what the topmost memories take in context, at peak.
- **Topmost count, and "stuck" memories:** merged memories that no rule will merge again until more arrive.
- **Mergyness:** 1 for perfectly even merges, 0 for pure rolling ([stage 6](#stage-6-mergyness-and-rules-that-maximize-it)).
- **Cost:** a prompt cache simulated per request, at OpenRouter's prices (November 2026, per million tokens):

  | Model | Input | Cache read | Cache write | Output |
  |---|---|---|---|---|
  | Claude Opus 5.5 | $4 | $0.20 | $5 (5-minute), $8 (1-hour) | $20 |
  | DeepSeek V4 Pro | $0.2088 | $0.0174 | none | $0.4176 |
  | DeepSeek V4.1 Flash | $0.051 | $0.018 | none | $0.567 |

  Anthropic's cache is modelled with its TTLs and breakpoints: for memory requests after the head, after the deepest
  recall pair above L1 and after the newest pair (as connectome mints them), and for the live context at the end of
  what's unchanged since the last request and at the end. DeepSeek's cache is modelled as a prefix cache that never
  expires. OpenRouter lists only the 5-minute write price; the 1-hour price is Anthropic's 2× rate.
- **Time** (from stage 5): uncached prompt tokens are processed at 10× the model's speed, and generating takes its
  speed. A memory call generates twice the memory's length (half of it reasoning); a live turn generates 2.5k.
  Speeds are OpenRouter's reported medians: Opus 5.5 82 tokens/s, V4.1 Flash 172 tokens/s.

## Stage 1: tree shape

### Rolling: merge from the oldest

Merges start at the oldest topmost memory and walk forward until they hold enough. The result of each merge becomes
the new oldest, so the next merge takes it again:

```
13-------------------------
10-------------------
7--------------
4--------
1--2--3--5--6--8--9--11-12-
```

At 100M tokens the oldest chunk is rewritten **947 times** (9,493 at 1B), and one memory covers 6,663 of the 6,667
chunks. Topmost tokens peak at 15k, and it never overflows. This is the shape everything after it tries to avoid.

### Same level only

Merge only memories of the same level: a pyramid. The oldest chunk is rewritten 4 times, but topmost tokens peak at
55k, which with 30k of head and tail doesn't fit under a 65k fold. Each level can hold memories short of a group, and
the levels keep growing.

### Skip memories already too big

Going from the oldest, skip a memory that already covers more than everything newer put together, and merge from
the first one that doesn't, through to the newest:

| Where a merge starts (100M tokens) | Oldest chunk rewritten | Peak topmost tokens | Total merge input |
|---|---|---|---|
| Oldest (rolling) | 947 | 15k | 115M |
| Same level only | 4 | 55k | 115M |
| Oldest not already too big, through to the newest | 10 | 31k | 115M |

Total merge input is the same for every rule, so pulling from other levels costs nothing extra. But this rule still
gains one stuck memory each time the session doubles. In general, a tree with N layers can end up with N memories,
none of which can merge:

```
f-------------------------------
e---------------e---------------e---------------
d-------d-------d-------d-------d-------d-------d-------
c---c---c---c---c---c---c---c---c---c---c---c---c---c---c---
b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-
```

### N settled layers ("6 settled")

The skip rule with a ratio that grows with the session: a memory is settled once it covers more than `ratio` times
everything newer, with `ratio = total_chunks ** (1 / N) - 1`. Since `(1 + ratio) ** N` is the whole session, only about
N memories can be settled at once:

```python
MAX_SETTLED_MEMORIES = 6
total_chunks = sum(memory.chunks_covered for memory in topmost)
ratio = total_chunks ** (1 / MAX_SETTLED_MEMORIES) - 1 # at 6,667 chunks, 3.3
covered_by_newer = total_chunks
for start, memory in enumerate(topmost):
    covered_by_newer -= memory.chunks_covered
    if memory.chunks_covered <= ratio * covered_by_newer:
        to_merge = topmost[start:] # through to the newest
        if len(to_merge) >= MIN_MEMORIES and sum(m.tokens for m in to_merge) >= CHUNK_TOKENS:
            return to_merge
        return None
return None
```

| 100M → 1B tokens | Stuck merged memories (peak) | Peak topmost tokens | Oldest chunk rewritten | Largest merge |
|---|---|---|---|---|
| Rolling | 1 → 1 | 15k → 15k | 947 → 9,493 | 152k |
| Skip rule (ratio 1) | 8 → 11 | 31k → 35k | 10 → 14 | 210k → 272k |
| 5 settled | 4 → 5 | 22k → 23k | 21 → 46 | 169k → 172k |
| **6 settled** | **5 → 5** | **23k → 25k** | **18 → 35** | **179k** |
| 8 settled | 6 → 7 | 25k → 27k | 13 → 24 | 189k → 209k |
| 10 settled | 7 → 8 | 27k → 30k | 11 → 19 | 196k → 211k |

At 10B tokens 6 settled reaches 67 rewrites. With 3 settled layers on 26 chunks it is rolling at the top and a
pyramid underneath:

```
30----------------------------------------------------------------
19----------------------------------------
11----------------------                  26-------------
5-----------9--------   15-------         23-------               34-------
1--2--3--4--6--7--8--10-12-13-14-16-17-18-20-21-22-24-25-27-28-29-31-32-33-35-
```

With 6 settled layers and the token limit (stage 4), up to memory 99 (merges take about 8 memories at 2k each):

```
57----------------------------------------------------------------------------------------------------------------------------------------------------92-------------------------------------------------------------------------------------------
25----------------------------------------------------------------50----------------------------------------------------------------                  75----------------------------------------------
9-----------------------18----------------------                  34----------------------43----------------------                                    66----------------------                        84----------------------
1--2--3--4--5--6--7--8--10-11-12-13-14-15-16-17-19-20-21-22-23-24-26-27-28-29-30-31-32-33-35-36-37-38-39-40-41-42-44-45-46-47-48-49-51-52-53-54-55-56-58-59-60-61-62-63-64-65-67-68-69-70-71-72-73-74-76-77-78-79-80-81-82-83-85-86-87-88-89-90-91-93-94-95-96-97-98-99-
```

Up to memory 3000 (2,630 chunks, 13 rows tall, so the worst chunk is rewritten 12 times; 370 of the 3,000 memories
are merges; topmost memories cover `[1930, 528, 141, 22, 8, 1]` chunks). Each chunk is 2 pixels wide and each row is
one level:

![6 settled + limit, to memory 3000](../memory-tree-images/6-settled-limit-to-3000-tall.png)

Up to memory 40,000 (35,053 chunks, about 525M tokens; 30 rows tall; 4,947 merges). It is a staircase of staircases,
and the long bars at the top left are rolling at the very top: the topmost memories cover `[29452, 5353, 219, 29]`
chunks, so one holds 84% of the session.

![6 settled + limit, to memory 40000](../memory-tree-images/6-settled-limit-to-40000-fit.png)

`6-settled-limit-to-40000.png` is the same tree at the scale of the others, 70,106 pixels wide.

### Merge only from 1 or 2 layers below (Fibonacci)

Merge a run of neighbours whose levels differ by at most 1. Merging pairs, this is a Fibonacci tree, and the topmost
memories are essentially the chunk count's Zeckendorf representation. Up to memory 99:

```
67----------------------------------------------------------------------------------------------------
41-------------------------------------------------------------
25-------------------------------------                        66-------------------------------------92-------------------------------------
15----------------------               40----------------------56----------------------               82----------------------
9--------------         24-------------34-------------         50-------------         65-------------76-------------         91-------------
5--------      14-------20-------      30-------      39-------46-------      55-------61-------      72-------      81-------87-------      97-------
3-----   8-----12----   18----   23----28----   33----37----   44----   49----53----   59----   64----70----   75----79----   85----   90----95----
1--2--4--6--7--10-11-13-16-17-19-21-22-26-27-29-31-32-35-36-38-42-43-45-47-48-51-52-54-57-58-60-62-63-68-69-71-73-74-77-78-80-83-84-86-88-89-93-94-96-98-99-
```

It grows without limit, but slowly: two neighbours get stuck only when their levels differ by at least 2. The chunk
count at which each extra topmost memory first appears:

| Topmost memories | 4 | 6 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|
| Merging 2 | 33 | 232 | 1,596 | 10,945 | 75,024 | |
| Merging 3 | 12 | 58 | 268 | 1,226 | 5,596 | 70,995 |

Each extra memory takes about 2.6× more chunks merging 2, and 2.1× merging 3. Merging at least 3 with no token
requirement: 11 → 14 rewrites and a 25k → 31k peak from 100M to 1B, but 3,330 merge calls against 6 settled's 934.
With the 15k-token requirement it peaked at 43k → 55k.

### Merge from 1, 2 or 3 layers below

Allowing a gap of up to 2 levels only slows the growth: each extra stuck memory now takes about 3.2× more chunks
merging 2, and 2.5× merging 3. Up to memory 99:

```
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
```

A hard cap on the count fails badly. Added to the 1–2 layer rule, force-merging the newest memories whenever the count
passes 12, it rewrote the oldest chunk 25,555 times at 1B tokens.

### Widening gap

The 1–3 layer rule, with the allowed gap widening as the tree gets taller, so the count stays near a target:

```python
MAX_TOPMOST_MEMORIES = 10
tallest_layer = max(memory.level for memory in topmost)
allowed_spread = max(2, math.ceil(2 * tallest_layer / MAX_TOPMOST_MEMORIES) - 1) # 2: children 1, 2 or 3 layers below
for start in range(len(topmost)):
    lowest_level = highest_level = topmost[start].level
    for end in range(start, len(topmost)):
        lowest_level = min(lowest_level, topmost[end].level)
        highest_level = max(highest_level, topmost[end].level)
        if highest_level - lowest_level > allowed_spread:
            break
        if end + 1 - start >= MIN_MEMORIES:
            return topmost[start:end + 1]
return None
```

| 100M → 1B → 10B tokens | 1–3 layers | Widening gap, target 10 |
|---|---|---|
| Topmost memories (peak) | 10 → 12 → 15 | **10 → 10 → 10** |
| Peak topmost tokens | 21k → 28k → 32k | 21k → 23k → 24k |
| Oldest chunk rewritten | 14 → 18 → 21 | 14 → 22 → 38 |

The count stays at about 2 × layers ÷ (gap + 1), assuming older memories sit on higher layers; that held in every
tree printed, but isn't proven.

### Smallest pair over a cap

Keep a target count (10); while over it, merge the neighbouring pair that covers the fewest chunks. The cap holds by
construction, but the rule evens out the memories' sizes, so every new chunk keeps folding into the newest memory:

| Ties go to | Most rewrites, 100M → 1B → 10B | Mean rewrites at 100M |
|---|---|---|
| The oldest pair | 845 → 7,986 → 91,639 | 253 |
| The newest pair | 942 → 9,400 → 78,506 | 244 |

Up to memory 99, ties to the oldest, then to the newest:

```
                                                                                                                                       94-------------------
                                                                                                                     80----------------92----------------
                                                                                 82-------------------68-------------78-------------   90-------------
96----------------------                        60-------------70----------------         58----------66----------   76----------      88----------
34----------40----------46----------52----------      32-------38-------44-------50-------56-------   64-------      74-------         86-------
12----14----16----18----20----22----24----26----28----30----   36----   42----   48----   54----      62----         72----            84----               98----
1--2--3--4--5--6--7--8--9--10-11-13-15-17-19-21-23-25-27-29-31-33-35-37-39-41-43-45-47-49-51-53-55-57-59-61-63-65-67-69-71-73-75-77-79-81-83-85-87-89-91-93-95-97-99-
```

```
                                                                                                                                    94----------------------
                                                                                                               78-------------------92-------------------
                                                                                                               76----------------   90----------------
                                                   80-------------------96----------------------64-------------74-------------      88-------------
66-------------                                             38----------46----------54----------62----------   72----------         86----------
32-------      56----------48----------40----------30-------36-------   44-------   52-------   60-------      70-------            84-------
   26----22----18----14----12----16----20----24----28----   34----      42----      50----      58----         68----               82----                  98----
1--2--3--4--5--6--7--8--9--10-11-13-15-17-19-21-23-25-27-29-31-33-35-37-39-41-43-45-47-49-51-53-55-57-59-61-63-65-67-69-71-73-75-77-79-81-83-85-87-89-91-93-95-97-99-
```

Up to memory 3000 (1,505 chunks), where the failure shows: each triangle is one rolling summary, its right edge
diagonal because each row up is the same memory absorbing one more chunk. The worst chunk is rewritten 192 times
(197 with ties to the newest), the mean 55:

![Smallest pair, ties to the oldest, to memory 3000](../memory-tree-images/smallest-pair-ties-oldest-to-3000.png)

![Smallest pair, ties to the newest, to memory 3000](../memory-tree-images/smallest-pair-ties-newest-to-3000.png)

### Age-weighted

Let a memory's allowed size grow with its age: over the cap, merge the group of k neighbours whose chunks, divided
by the chunks newer than it, are fewest. This works like an exponential histogram, or a t-digest with a logarithmic
scale function:

```python
# topmost is oldest first; the higher the score, the worse a merge this would be
best_start, best_score, chunks_newer = None, float('inf'), 0
for start in range(len(topmost) - MERGE_SIZE, -1, -1):
    chunks_in_group = sum(memory.chunks_covered for memory in topmost[start:start + MERGE_SIZE])
    score = chunks_in_group / (chunks_newer + 1) # +1 so the newest group doesn't divide by zero
    if score <= best_score: # ties go to the older group
        best_start, best_score = start, score
    chunks_newer += topmost[start + MERGE_SIZE - 1].chunks_covered
```

| 100M → 1B → 10B tokens | Most rewrites | Tokens sent, with head and recall | Merge calls |
|---|---|---|---|
| Smallest pair | 845 → 7,986 → 91,639 | 304M → 3.1B → 31.7B | 6,657 → 66,657 → 666,660 |
| Age-weighted pairs | 17 → 25 → 38 | 292M → 3.0B → 30.6B | 6,657 → 66,657 → 666,660 |
| Age-weighted, 3 at a time | 11 → 21 → 52 | 196M → 2.0B → 20.2B | 3,329 → 33,329 → 333,330 |
| Widening gap, target 10 | 14 → 22 → 38 | 181M → 1.8B → 18.5B | 3,331 → 33,330 → 333,332 |

It breaks the id walk: about 80% of merges at 100M don't end at the newest memory. Up to memory 99, pairs:

```
70----------------------------------------------
36----------------------50----------------------62----------------------78----------------------92----------------------
20----------26----------32----------40----------44----------52----------58----------66----------74----------82----------88----------96----------
12----14----16----18----22----24----28----30----34----38----42----46----48----54----56----60----64----68----72----76----80----84----86----90----94----98----
1--2--3--4--5--6--7--8--9--10-11-13-15-17-19-21-23-25-27-29-31-33-35-37-39-41-43-45-47-49-51-53-55-57-59-61-63-65-67-69-71-73-75-77-79-81-83-85-87-89-91-93-95-97-99-
```

Up to memory 3000, there are no rolling towers. Pairs: 13 rows, worst 12 rewrites, mean 9.2, topmost covering
`[703, 422, 233, 72, 40, 24, 6, 3, 1, 1]` chunks. Three at a time (2,003 chunks): 10 rows, worst 9, mean 6.2.

![Age-weighted pairs, to memory 3000](../memory-tree-images/age-weighted-pairs-to-3000-tall.png)

![Age-weighted, 3 at a time, to memory 3000](../memory-tree-images/age-weighted-threes-to-3000-tall.png)

The images without `-tall` are the same trees at the scale of the smallest-pair ones.

Variants of age-weighted, 3 at a time and capped at 10. None beat it:

| 100M → 1B → 10B tokens | Worst rewrites | Mean rewrites | Tokens sent |
|---|---|---|---|
| **Age-weighted** | 11 → 21 → 52 | 7.7 → 11 → 17 | 196M → 2.0B → 20B |
| Weaker age curve (age^0.5) | 43 → 179 → 666 | 12 → 32 → 93 | 205M → 2.1B → 21B |
| Stronger age curve (age^1.5) | 16 → 25 → 43 | 9.8 → 14 → 20 | 188M → 1.9B → 20B |
| Avoid re-merging heavily rewritten memories | 10 → 24 → 64 | 7.6 → 12 → 20 | 200M → 2.0B → 20B |
| Rebuild from the L1s each time the session doubles | 11 → 13 → 52 | 7.5 → 9.6 → 13 | 279M → 4.9B → 44B |
| A perfectly balanced tree of threes (log₃ chunks) | 8.0 → 10.1 → 12.2 | | |

## Stage 2: cost with caching

A merge near the front of the recall list invalidates the cached prefix after it, so rules whose merges don't end at
the newest memory pay more. Memory formation cost for a 100M-token session (requests at the cache model of
[How rules are measured](#how-rules-are-measured), memories of 3k tokens of output each):

| Rule | Merges | Opus, 5m cache, a chunk every 3 min | Opus, 5m, every 10 min | Opus, 1h, every 10 min | V4 Pro | V4.1 Flash |
|---|---|---|---|---|---|---|
| Rolling | 947 | $1,460 | $2,037 | $1,500 | $57 | $27 |
| **6 settled** | 934 | **$1,435** | **$2,157** | **$1,481** | **$59** | **$27** |
| 1–3 layers, or widening gap | 3,331 | $1,613 | $2,363 | $1,663 | $64 | $32 |
| Age-weighted, 3 at a time | 3,329 | $1,710 | $2,625 | $1,766 | $67 | $34 |
| Age-weighted pairs | 6,657 | $2,081 | $3,136 | $2,161 | $76 | $42 |
| Smallest pair | 6,657 | $1,863 | $3,308 | $1,906 | $72 | $42 |

The ordering held at 10M and 1B tokens. Age-weighted and the widening gap make the same number of merges, so their
gap is purely cache misses; a score penalty for merges that invalidate the cache saved only 3%. The bigger factor is
merge count: 6 settled merges about 8 memories at a time.

## Stage 3: background formation and folds

The formation model from here on: memories form in the background as chunks leave the tail, one worker at a time,
and don't change the context. Only at a fold (past 90k) does the context change, down to 65k with the most recent
memories, pausing if the memories it needs aren't written yet. Live requests are counted too, since folds invalidate
the live cache.

For a 100M-token session, 25-second turns and 45-second memory calls:

| Rule | Opus: live + memories | Opus total | V4 Pro | V4.1 Flash | Pauses (time) | Folds that missed 65k |
|---|---|---|---|---|---|---|
| Rolling | $1,689 + $1,459 | $3,149 | $150 | $86 | 0 | 0 |
| **6 settled** | **$1,703 + $1,434** | **$3,137** | **$150** | **$87** | **548 (4.0 h)** | **69** |
| Widening gap, target 10 | $1,860 + $1,612 | $3,472 | $162 | $95 | 65 (25 min) | 1 |
| Age-weighted, 3 at a time | $1,855 + $1,709 | $3,564 | $163 | $97 | 1,247 (9.6 h) | 121 |
| Smallest pair | $1,822 + $1,863 | $3,685 | $167 | $104 | 1,204 (10.5 h) | 25 |
| Age-weighted pairs | $1,885 + $2,081 | $3,966 | $175 | $105 | 1,684 (12.0 h) | 350 |
| Same level only | $1,885 + $1,452 | $3,336 | $159 | $93 | 4,083 (18.9 h) | 3,226 |

With timing coming from the work itself, the 5-minute cache stays warm: a 1-hour cache costs about 20% more on Opus
($3,774 for 6 settled).

## Stage 4: never overflow

Most rules bound how many memories exist, not how many tokens they hold, so long memories overflow them. The stress
test runs a 100M-token session with every memory at 40, 2k, 5k, 10k or 20k tokens. Peak context, with memories of
20k:

| Rule | Peak context |
|---|---|
| Rolling | 89.6k |
| 6 settled | 185k |
| Widening gap, age-weighted 3s | 245k |
| Same level | 365k |

Only rolling stays under the fold by itself. **The token limit** fixes it for any rule: when the rule finds nothing to
merge but the topmost memories hold more than 43k, merge the newest three anyway.

```python
MEMORY_TOKEN_LIMIT = 43000 # 90k fold - 2k tools - 10k head - 20k tail - 15k chunk still open
if to_merge is None and len(topmost) >= 2 and sum(m.tokens for m in topmost) > MEMORY_TOKEN_LIMIT:
    to_merge = topmost[-3:] # the newest, so the id walk still works
```

Each forced merge lowers the count, so it stops at 43k or at one memory, and the context after a fold is at most
90k, as long as memories are bounded (20k at most here). With the limit, no rule passed 90k in any stress test. The
valid rules, for a 100M-token session:

| Rule | Opus total | V4 Pro | Paused | Most rewrites | At 5k memories: Opus, paused, rewrites |
|---|---|---|---|---|---|
| **6 settled + limit** | **$3,137** | **$150** | **4.0 h** | **18** | **$3,667, 16.9 h, 21** |
| Rolling | $3,149 | $150 | 0 | 947 | $3,802, 0, 3,331 |
| Widening gap + limit | $3,472 | $162 | 0.4 h | 14 | $3,908, 39.9 h, 815 |
| 1–3 layers + limit | $3,472 | $162 | 0.4 h | 14 | $3,941, 35.8 h, 2,232 |
| Age-weighted 3s + limit | $3,564 | $163 | 9.6 h | 11 | $4,043, 37.0 h, 3,328 |
| Same level + limit | $3,654 | $170 | 70 h | 602 | $4,037, 36.7 h, 3,253 |
| Smallest pair + limit | $3,685 | $167 | 10.5 h | 845 | $4,043, 37.0 h, 3,328 |
| Age-weighted pairs + limit | $3,966 | $175 | 12.0 h | 17 | $4,043, 37.0 h, 3,328 |

At 5k memories the limit triggers constantly for most rules, and they turn into rolling summaries. 6 settled stays at
21 rewrites, because its wide merges keep the topmost memories under 43k without help.

The guarantee also needs three things no merge rule provides: merges have to succeed (connectome stops forming
memories after a refusal), no single message can be enormous (a huge tool result sits raw in the head or tail), and
the 43k assumes about 2k of tools.

## Stage 5: real model speeds

The same valid rules with time taken from model speeds ([How rules are measured](#how-rules-are-measured)), for a
100M-token session with normal 2k memories:

| Rule | Opus 5.5 (5m cache) | Opus session | Opus pauses | V4.1 Flash | Flash session | Flash pauses |
|---|---|---|---|---|---|---|
| **6 settled + limit** | **$3,327** | **435 h** | **1,057 (15.1 h)** | **$91.5** | **202 h** | **1,033 (6.5 h)** |
| Rolling | $3,312 | 423 h | 525 (5.5 h) | $90.7 | 198 h | 462 (1.0 h) |
| Widening gap + limit | $3,771 | 433 h | 231 (1.3 h) | $100.9 | 201 h | 212 (0.5 h) |
| Age-weighted 3s + limit | $3,900 | 453 h | 2,007 (20.2 h) | $102.1 | 207 h | 1,880 (9.0 h) |
| Smallest pair + limit | $4,097 | 452 h | 1,611 (18.2 h) | $111.6 | 205 h | 1,602 (8.7 h) |
| Age-weighted pairs + limit | $4,331 | 458 h | 2,255 (23.3 h) | $113.0 | 211 h | 2,247 (11.0 h) |
| Same level + limit | $6,244 | 740 h | 6,079 (240 h) | $108.4 | 264 h | 6,078 (63.5 h) |

1–3 layers + limit matched the widening gap exactly. A 1-hour cache costs 18% more on Opus ($3,928 for 6 settled).
At 5k memories on Opus, 6 settled pauses 174 of 598 hours, since a memory takes over two minutes to write and the
background worker falls behind; it is still the cheapest there ($5,249).

## Stage 6: mergyness, and rules that maximize it

### The measure

Every merge rewrites the chunks under it, and does "balancing work" equal to the entropy of how those chunks split
among its children. A merge of equal children does the most; gluing a tiny piece onto a huge memory does almost none:

```python
def mergyness(merges): # each merge is a list of how many chunks each child covers
    work = cost = 0
    for children in merges:
        total = sum(children)
        entropy = -sum(c / total * log2(c / total) for c in children)
        work += total * entropy              # how evenly this merge split its chunks
        cost += total * log2(len(children))  # the most an equal split could have done
    return work / cost
```

A perfect binary tree scores 1.0 and a pure rolling tree of 1,024 scores 0.0195, as expected. By the chain rule of
entropy, total work equals Σ span × log₂ span over the topmost memories, which every run checks.

| Rule | Mergyness, 100M → 1B → 10B | Small / mid merges at 100M | Mean rewrites at 100M | Mergyness at 5k memories |
|---|---|---|---|---|
| Age-weighted pairs + limit | 0.93 → 0.91 → 0.85 | 0.94 / 0.93 | 12.0 | 0.005 |
| Age-weighted 3s + limit | 0.92 → 0.85 → 0.66 | 0.93 / 0.91 | 7.7 | 0.005 |
| 1–3 layers + limit | 0.86 → 0.85 → 0.85 | 0.85 / 0.86 | 9.2 | 0.010 |
| Widening gap + limit | 0.86 → 0.72 → 0.56 | 0.85 / 0.86 | 9.2 | 0.041 |
| 6 settled + limit | 0.42 → 0.31 → 0.23 | 0.66 / 0.35 | 9.5 | 0.50 |
| Same level + limit | 0.05 → 0.01 → 0.00 | 0.51 / 0.04 | 149 | 0.005 |
| Smallest pair + limit | 0.04 → 0.01 → 0.00 | 0.21 / 0.03 | 253 | 0.005 |
| Rolling | 0.01 → 0.00 → 0.00 | 0.40 / 0.01 | 473 | 0.005 |

Small merges cover up to 64 chunks, mid ones 65–4,096. The plain same-level pyramid scores 0.999 but can overflow.
The score overstates the harm of wide merges: 6 settled scores half of age-weighted 3s, but its mean rewrites are
only 23% higher, since a wide merge absorbs many memories in one rewrite.

### Rules that maximize it

Picking whichever merge scores best now backfires (0.22), since the score rates merges made and not what they leave
behind. Its natural optimum works: **even 3s**, which merges any three neighbours covering the same number of chunks
and uses the token limit only when forced (then the most even three):

```python
for start in range(len(topmost) - 3, -1, -1): # newest first, so a cascade stays at the end
    group = topmost[start:start + 3]
    if group[0].chunks_covered == group[1].chunks_covered == group[2].chunks_covered:
        return group
```

| Rule (100M tokens) | Mergyness | Mean / worst rewrites | Opus 5.5 | Opus session (paused) | V4.1 Flash |
|---|---|---|---|---|---|
| **Even 3s + limit** | **1.00** | **7.9 / 8** | **$3,836** | **451 h (18.4 h)** | **$102** |
| 6 settled + limit | 0.42 | 9.5 / 18 | $3,327 | 435 h (15.1 h) | $92 |
| 1–3 layers + limit | 0.86 | 9.2 / 14 | $3,771 | 433 h (1.3 h) | $101 |
| Age-weighted 3s + limit | 0.92 | 7.7 / 11 | $3,900 | 453 h (20.2 h) | $102 |
| Even 3s, also forced over a cap of 10 | 0.95 | 7.9 / 9 | $3,811 | 443 h (11.2 h) | $102 |
| Most even of 2–8, cap 10 | 0.89 | 13.2 / 20 | $4,290 | 454 h (20.0 h) | $112 |
| Best score now, 3s, cap 10 | 0.22 | 33.1 / 119 | $3,928 | 458 h (25.2 h) | $101 |

Even 3s is the pyramid from stage 1, so by itself it overflows; the limit is what makes it valid. Stress test, in
under 10 seconds:

| Session and memory size | Peak topmost tokens | Context at most | Forced merges | Mergyness | Worst rewrites |
|---|---|---|---|---|---|
| 1B, normal 2k | 41.1k | 88.1k | 0 | 1.00 | 10 |
| 1B, all 40 | 0.8k | 47.8k | 0 | 1.00 | 10 |
| 1B, all 5k | 40.0k | 87.0k | 14,826 of 33,330 | 0.77 | 19 |
| 1B, a mix of sizes | 43.0k | 90.0k | 4,736 of 33,331 | 0.20 | 115 |
| 1B, all 20k | 40.0k | 87.0k | nearly all | 0.00 | 33,333 |
| 4.5B, normal 2k | 42.9k | 89.9k | 19 of 149,992 | 1.00 | 11 |
| 4.5B, normal 2k, no limit | 45.1k | 92.1k, over the fold | | 1.00 | 11 |

### The k-binomial transform

A schedule whose memory count is capped by arithmetic, after Bentley and Saxe's work on dynamic data structures: the
chunk count (in units of 3) is written as a sum of exactly k binomial coefficients, and each memory is one term:

```python
k = 10                                     # how many memories the tree may hold
digit = [i - 1 for i in range(k + 1)]      # chunks / 3 == sum(comb(digit[i], i) for i in 1..k)
# every 3 chunks, add one to the number and merge whatever that collapses
j = 1
while j < k and digit[j] + 1 >= digit[j + 1]:
    j += 1
digit[j] += 1
for i in range(1, j):
    digit[i] = i - 1
keep = sum(1 for i in range(j + 1, k + 1) if digit[i] >= i)
# merge topmost[keep:] into one memory
```

| 100M → 1B tokens | Most topmost memories | Worst rewrites | Mean rewrites | Mergyness | Opus at 100M | Session (paused) |
|---|---|---|---|---|---|---|
| **Binomial, k=10** | **13, fixed** | **5 → 8** | **4.6 → 7.1** | **0.82 → 0.72** | **$3,651** | **448 h (19.8 h)** |
| Binomial, k=15 | 18, fixed | 4 → 6 | 3.7 → 5.3 | 0.90 → 0.83 | $3,960 | 489 h (48 h) |
| Even 3s + limit | grows until the limit | 8 → 10 | 7.9 → 9.7 | 1.00 → 1.00 | $3,836 | 451 h (18.4 h) |
| 6 settled + limit | about 13 | 18 → 35 | 9.5 → 16.2 | 0.42 → 0.31 | $3,327 | 435 h (15.1 h) |

Every merge ends at the newest memory, and the memory sizes matched the arithmetic exactly. It moves the token limit
rather than removing it: 13 memories have to fit the 43k budget, about 3.3k each.

## Stage 7: memories that grow with their level

### 1k more per level, without end

Every rule so far assumed memories stay near their target. If instead each level's memories are 1k bigger (L1 2k, L2
3k, ...), the token limit makes things worse, since each forced merge raises the level. For a 100M-token session at a
43k budget:

| Rule | Peak topmost tokens | Highest level | Topmost at the end | Under 43k? |
|---|---|---|---|---|
| **Budget tree** | **41k** | **L6** | **9** | **Yes** |
| Budget tree, at most 8 L1s per merge | 41k | L7 | 12 | Yes |
| Binomial k=10 + limit | 6.0M | L6043 | 1 | No |
| Even 3s + limit | 6.1M | L6095 | 1 | No |
| 6 settled + limit | 4.5M | L4546 | 1 | No |

**The budget tree** builds the growth into the schedule. Fill the budget with memories one level down, merge them all
into one memory at this level, and carry on with the budget that leaves:

```python
def plan(budget, level, floor):
    if budget < size(1):
        return
    if level == 1:
        for _ in range(budget // size(1)):
            yield "form an L1"
        return
    yield from plan(budget, level - 1, floor)                 # fill the whole budget one level down
    yield ("merge topmost[floor:] into one", floor)           # collapse it into one memory at this level
    yield from plan(budget - size(level), level, floor + 1)   # carry on with what's left
```

The top level does the same with no ceiling on the level: after `plan(budget, 1, 0)`, repeatedly merge everything
into one memory at the next level L, and continue with `plan(budget - size(L), L, 1)`. Every merge ends at the newest
memory, so the id walk works. Because each level is bigger, any rule has a finite ceiling under this model; the budget
tree's:

| Fold at | Memory budget | Session the guarantee covers |
|---|---|---|
| 90k | 43k | 669M tokens |
| 110k | 63k | 16.8B tokens |
| 130k | 83k | 270B tokens |
| 150k | 103k | 3.2T tokens |

At 100M tokens it costs $4,397 on Opus (560 h, 101 h paused) and $104 on Flash. Its widest merge takes 21 L1s, about
315k tokens of raw input.

### 1.5k more per level, flat at 15k

With L1 at 2k, rising 1.5k per level and flat at 15k from about L10, a memory can't grow past 15k, so the budget always
fits the next level and **the budget tree holds at any session length**. At a 43k budget (fold at 90k), 100M → 1B tokens:

| Rule | Peak topmost tokens | Worst rewrites | Mean rewrites | Mergyness | Opus at 100M | Session (paused) |
|---|---|---|---|---|---|---|
| **Budget tree** | **41k** | **10 → 55** | **9.5 → 45.9** | **0.64 → 0.25** | **$4,755** | **597 h (132 h)** |
| Budget tree, at most 8 L1s | 41k | 11 → 56 | 10.4 → 46.5 | 0.62 → 0.25 | $4,877 | 606 h (139 h) |
| 6 settled + limit | 43k | 60 → 387 | 23.8 → 125 | 0.30 → 0.08 | $6,050 | 754 h (271 h) |
| Binomial k=10 + limit | 43k | 227 → 2,138 | 89 → 713 | 0.08 → 0.01 | | |
| Even 3s + limit | 43k | 1,082 → 11,082 | 526 → 5,526 | 0.02 → 0.00 | $7,021 | 862 h (361 h) |

With memories bounded the limit rules are valid again, but growing memories trigger the limit so often that they
collapse into rolling. Only about two 15k memories fit in 43k, so past the plateau the top of any tree is somewhat
rolling, and one memory covers 93–99% of the session.

**Raising the memory budget to 45k** (fold trigger 92k) helps more than its size suggests, since each extra 2k lets the
tree stay shallower before it starts rolling at the top:

| Budget tree | 43k budget, fold at 90k | 45k budget, fold at 92k |
|---|---|---|
| Worst rewrites, 100M → 1B | 10 → 55 | **8 → 43** |
| Mean rewrites, 100M → 1B | 9.5 → 45.9 | **7.6 → 36.8** |
| Mergyness, 100M → 1B | 0.64 → 0.25 | **0.71 → 0.31** |
| Opus 5.5 at 100M | $4,755 | **$4,682** |
| Session (paused) | 597 h (132 h) | **584 h (120 h)** |
| V4.1 Flash at 100M | $109.6 | **$109.1** |

At 45k the other rules, for comparison: 6 settled + limit reaches 37 → 237 worst rewrites and $5,579 on Opus; even 3s +
limit 651 → 6,651 and $7,076. Limiting the budget tree's merges to 8 L1s brings its widest merge from 22 down to 13
pieces, for about one more rewrite and $4,834.

## Conclusion and open questions

Under the plateau model, use **the budget tree with a 45k memory budget** (fold trigger 92k). It is the only rule
tested that keeps the topmost memories under budget at any session length while memories grow with their level, it is
the cheapest valid rule in that model, and every merge ends at the newest memory.

Open:

- **The fold target.** 5,396 of 5,730 folds missed 65k, and almost every fold paused: once the budget fills, the
  context after a fold is at least 77k (2k tools + 10k head + 45k memories + 20k tail). A target of about 80k should
  remove most pauses without touching the guarantee. Not yet simulated.
- **Real memory sizes.** The plan reserves an expected size per level, so a memory that comes back bigger can exceed
  the budget. Pricing each level from recent memories' actual mean size (as Anima does), and capping rendered memories
  at 15k (Anima's host caps at 10k), would enforce the assumption. Not decided.
- **The conditions from stage 4:** merges have to succeed, no single message can be enormous, and the budget assumes
  about 2k of tools.
- Everything here measures tree shape, cost and time, not how much meaning survives repeated rewriting.

## Ideas not tested

These need a real model to judge. Most promising first:

1. **Reverse water-filling (rate-distortion theory):** cap total tokens, not memory count, and let a memory's length
   grow with what it covers, say with the log of its chunks.
2. **Hindsight (information bottleneck):** merges happen after the fact, so show the summarizer a little of what came
   later, and it can keep what turned out to matter.
3. **Topic-aware merging (V-optimal histograms, contiguity-constrained Ward clustering):** weight the score by how
   similar neighbours are, so merges happen inside a topic rather than across one.
4. **Successive refinement (Equitz–Cover):** a parent keeps the gist and each child stores only what the parent dropped,
   so unfolding adds detail instead of repeating it.
5. **Seam memories (MERA, from renormalization physics):** write a small bridge memory across a boundary before merging
   over it.
6. **Shifted grids (the "one-third trick"):** run 2–3 trees with offset boundaries so any topic sits whole inside one
   memory. It multiplies cost.
7. **Prolly trees:** pick boundaries from a hash of the content, so forks produce identical memories for shared
   history. Depth still grows, so it would need a bound too.
8. **Round-robin databases, grandfather-father-son backups:** fixed layers on calendar boundaries, dropping the oldest.
   The only one with a hard limit on rewrites, but old history leaves the context and survives only in the log.
9. **ARC or Belady-style caching:** unfold what the model keeps recalling. That belongs in choosing what a fold shows,
   since the tree itself wouldn't change.

## Appendix: finding the topmost memories

With every memory in one `memories.jsonl`, ids counting up from 0, and each merged memory listing its children in
order, the topmost memories can be found by walking ids from the newest: a memory's subtree is written right before it,
so the memory just before its oldest descendant ends the previous subtree.

```python
def topmost_memories(memories):
    topmost = []
    memory = memories.last()
    while memory is not None:
        topmost.append(memory)
        oldest_descendant = memory
        while oldest_descendant['children']:
            oldest_descendant = memories.get('id', oldest_descendant['children'][0])
        if oldest_descendant['id'] == 0:
            break
        memory = memories.get('id', oldest_descendant['id'] - 1) # that memory's tree ends right before this one's starts
    topmost.reverse() # oldest first
    return topmost
```

This holds as long as every merge ends at the newest memory, including merges across levels. `sim.py` checks it, with
three other methods, against the true topmost memories after every step of 25 random sessions:

| Merges | Id walk | Stop at the first memory already covered | Jump by message ranges | Full backwards scan |
|---|---|---|---|---|
| Merge-first, within a level | always right | wrong 3,782 of 4,254 times | always right | always right |
| Across levels, ending at the newest | always right | wrong 3,758 of 4,355 times | always right | always right |
| Some not ending at the newest | wrong 3,550 of 4,352 times | wrong 4,082 times | wrong 3,547 times | wrong 1,315 times |

For rules whose merges don't end at the newest memory (age-weighted, smallest pair), scan the file backwards once when
a session opens and sort the survivors by their first message, then keep the topmost memories in memory as merges
happen.

## The scripts

Each script runs from this folder with `python3 NAME.py`; they find each other through their own location. Times are
from one run, four scripts at a time. The study's session sizes make some of them slow; shrink the session lengths in
their last lines for a quick look.

| Script | What it does | Section | Time |
|---|---|---|---|
| `sim.py`, `ex.py` | Checks ways of finding the topmost memories in a `memories.jsonl` (needs `../jsonlparse.py`) | [Appendix](#appendix-finding-the-topmost-memories) | 41 s + <1 s |
| `shape.py` | Rolling, same level, the skip rule | [Rolling](#rolling-merge-from-the-oldest) | <1 s |
| `ratio_to_newest.py` | The skip rule, through to the newest memory | [Skip rule](#skip-memories-already-too-big) | <1 s |
| `dial.py` | N settled layers at 100M and 1B; draws 26 chunks with 3 settled layers | [N settled layers](#n-settled-layers-6-settled) | 4 s |
| `fib.py` | 1–2 layer rules against 6 settled, with head and recall counted; draws 14 chunks | [Fibonacci](#merge-only-from-1-or-2-layers-below-fibonacci) | 8 s |
| `layers_draw.py` | 1–2 layers merging pairs, drawn to memory 99; when each extra topmost memory appears | [Fibonacci](#merge-only-from-1-or-2-layers-below-fibonacci) | 5 s |
| `layers_larger.py` | 1–2 layers merging at least 3 or 4 | [Fibonacci](#merge-only-from-1-or-2-layers-below-fibonacci) | 4 s |
| `layers3_draw.py` | 1–3 layers drawn to memory 99; its growth; a hard cap on the count | [1, 2 or 3 layers](#merge-from-1-2-or-3-layers-below) | 56 s |
| `widening.py` | The widening gap at 100M, 1B and 10B | [Widening gap](#widening-gap) | 46 s |
| `pairs.py` | Smallest pair over a cap, both tie-breaks; draws both to memory 99 | [Smallest pair](#smallest-pair-over-a-cap) | 23 s |
| `aged.py` | Age-weighted, pairs and 3s; draws pairs to memory 99 | [Age-weighted](#age-weighted) | 35 s |
| `wild.py` | Age-weighted variants: age curves, wear levelling, rebuilding | [Age-weighted](#age-weighted) | 62 s |
| `render.py` | `smallest-pair-ties-*-to-3000.png` | [Smallest pair](#smallest-pair-over-a-cap) | 1 s |
| `render_aged.py` | `age-weighted-*-to-3000*.png` | [Age-weighted](#age-weighted) | <1 s |
| `render_settled.py` | `6-settled-limit-to-3000*.png`, and the text tree to memory 99 | [N settled layers](#n-settled-layers-6-settled) | <1 s |
| `render_long.py` | `6-settled-limit-to-40000*.png` | [N settled layers](#n-settled-layers-6-settled) | 2 s |
| `cost.py` | Memory formation cost with caching; the merge rules the later scripts share | [Stage 2](#stage-2-cost-with-caching) | 36 s |
| `live.py` | Background formation, folds and pauses, live and memory requests | [Stage 3](#stage-3-background-formation-and-folds) | 24 s |
| `guarantee.py` | Stress test with 40-token to 20k memories, with and without the token limit | [Stage 4](#stage-4-never-overflow) | 4.3 min |
| `guarantee_rest.py` | The same for age-weighted pairs and smallest pair | [Stage 4](#stage-4-never-overflow) | 64 s |
| `timed.py` | Time from model speeds; the timed model the later scripts share | [Stage 5](#stage-5-real-model-speeds) | 57 s |
| `mergy.py` | Mergyness, checked on known trees, for every valid rule | [Stage 6](#the-measure) | 1.6 min |
| `optimal.py` | Rules that maximize mergyness, against the leading rules | [Stage 6](#rules-that-maximize-it) | 83 s |
| `forever.py` | Even 3s stress test, to 4.5B tokens and with hostile sizes | [Stage 6](#rules-that-maximize-it) | 8 s |
| `binomial.py` | The k-binomial schedule | [k-binomial](#the-k-binomial-transform) | 4 s |
| `budget.py` | The budget tree against the limit rules, memories growing with their level: `python3 budget.py [growing\|plateau] [budget in k]` (default `plateau 45`) | [Stage 7](#stage-7-memories-that-grow-with-their-level) | 10–22 s |

The renderers write to `../memory-tree-images`, or to a folder given as their argument.
