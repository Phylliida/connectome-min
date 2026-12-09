
import math
import json
from functools import partial

def estimate_text_tokens(text: str, adaptive):
    return math.ceil(len(text.encode("utf-16-le")) / 4.)

def estimate_block_tokens(block: Block, adaptive):
    estimate = 0
    if block.text: estimate += estimate_text_tokens(block.text, adaptive=adaptive) # thinking, text, sometimes tools
    if block.data: estimate += estimate_text_tokens(json.dumps(block.data, separators=(',', ':'), ensure_ascii=False), adaptive=adaptive) # tool calls and results
    if block.kind == BlockKind.IMAGE: estimate += IMAGE_TOKENS
    if block.kind == BlockKind.AUDIO: estimate += AUDIO_TOKENS
    if block.kind == BlockKind.VIDEO: estimate += VIDEO_TOKENS
    if block.kind == BlockKind.DOCUMENT: estimate += DOCUMENT_TOKENS
    return estimate


def estimate_message_tokens(message: Message, adaptive=True):
    return sum(map(partial(estimate_block_tokens, adaptive=adaptive), message.blocks))
