from typing import List
from enum import StrEnum


typedef Participant = str
typedef MessageID = long

FIRST_MESSAGE_ID = 0

class BlockKind(StrEnum):
    TEXT = 'text'
    THINKING = 'thinking'
    REDACTED_THINKING = 'redacted_thinking'
    TOOL_USE = 'tool_use'
    TOOL_RESULT = 'tool_result'
    IMAGE = 'image'
    DOCUMENT = 'document'
    AUDIO = 'audio'
    VIDEO = 'video'

@dataclass(frozen=True)
class Block:
    kind: BlockKind
    tool: Option[str] # tool_use: tool id; tool_result: toolUseId
    text: Option[str] # thinking text, message text, sometimes tool text
    data: Option[Any] # json data, usually for tools
    path: Option[str] # image, document, audio, or video path


@dataclass(frozen=True)
class Message:
    id: MessageID  # counts up from 0
    participant: Participant
    content: List[Block] # content is always at least one entry, empty arrays should turn into single text entry with blank str text


# L1 Merging -> convert raw transcripts into summaries.
# This needs diffrent prompting and handling from L2 and further
MESSAGES_JSON_PATH = "messages.jsonl"
SESSION_JSON_PATH = "session.json"
CHUNKS_JSON_PATH = "chunks/chunks{level}.jsonl"
def chunks_json_path(leve):
    return CHUNKS_JSON_PATH.format(level)

def ensure_exists(path):
    os.path.mkdirs(path, make parents too=True)
    touch file to make it real if it is empty
    return path

def session_messages_json(session_path: Path):
    return JsonlFile(ensure_exists(os.path.join(session_path, MESSAGES_JSON_PATH)), class_factory=idk some message factory)

def session_chunks_json(session_path: Path, level: int):
    return JsonlFile(ensure_exists(os.path.join(session_path, chunks_json_path(level)))


@dataclass(frozen=True)
class Config:                             # config.rs: JSON names are the field names; missing ones take these defaults
    # chunks and windows
    target_chunk_tokens: float = 3000.0           # targetChunkTokens: a chunk closes at this many text-only tokens; a merge's goal
    recent_window_tokens: float = 30000.0         # recentWindowTokens: newest tokens kept raw
    l1_holdback_chunks: int = 1                   # l1HoldbackChunks: newer chunks an L1 waits for
    max_live_images: int = 6                      # maxLiveImages: images the tail keeps, newest first
    max_live_image_bytes: int = 20 * 1024 * 1024  # maxLiveImageBytes
    # planning (planner.rs)
    slack: float = 0.1                            # folding over W stops at W * (1 - slack)
    unfold_below: float = 0.8                     # below W * unfold_below, unfold toward the target
    merge_threshold: int = 6                      # mergeThreshold: k, for merges by count; fixed for a session
    merge_by_count: bool = False                  # merge k at a time and never lift; on only from a session's start
    min_merge_memories: int = 3                   # fewest a merge by tokens or a lift takes (escalated: 2, once none is due at this)
    over_budget_grace: float = 0.02               # overBudgetGraceRatio
    # rendering
    summary_label: str = 'What do you remember from earlier?'   # summaryContextLabel
    summary_participant: str = 'Claude'           # summaryParticipant (the harness sets 'assistant')
    # memory formation (memory.rs)
    compression_model: str = ''                   # compressionModel: the summarizer, whose voice memories are in
    summary_target_tokens: float = 2000.0         # summaryTargetTokens: the length the instruction asks for
    compression_max_tokens: float | None = None   # compressionMaxTokens: a request's max_tokens when > 0
    min_chunk_chars: int = 200                    # minChunkCharsForLLM: text-only chunks under this get a stub
    recall_budget_tokens: float = 100_000.0       # compressionRecallBudgetTokens: recall pairs a request replays
    compression_image_bytes: int = 12 * 1024 * 1024   # maxCompressionImageBytes: inline image bytes a request keeps
    attempt_limit: int = 3                        # failed attempts at one memory before it waits for new messages
