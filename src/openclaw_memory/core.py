import uuid
import time
import pickle
import threading
from typing import Any, Dict, List, Optional, Tuple, Set, Union
from dataclasses import dataclass, field
from enum import Enum, auto

# --- Enums ---

class MemoryTier(Enum):
    """Four-tier memory hierarchy inspired by cognitive architectures."""
    WORKING    = auto()   # Hot, small, ultra-fast  (like L1 cache)
    EPISODIC   = auto()   # Conversation / event memories
    SEMANTIC   = auto()   # Distilled facts & knowledge
    PROCEDURAL = auto()   # How-to, tool usage patterns, workflows

class MemoryOp(Enum):
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    MERGE  = "MERGE"

# --- Configuration ---

@dataclass
class MemoryConfig:
    """Central configuration knobs."""
    micropartition_max_records: int = 64
    micropartition_max_bytes: int = 65_536
    max_partitions_per_tier: int = 1024
    compaction_threshold: float = 0.70
    bloom_expected_items: int = 10_000
    bloom_fp_rate: float = 0.01
    enable_inverted_index: bool = True
    enable_zone_maps: bool = True
    enable_bloom_filter: bool = True
    working_memory_capacity: int = 128
    default_ttl_seconds: float = 86_400 * 30
    relevance_half_life: float = 86_400 * 7
    min_importance: float = 0.05
    persist_to_disk: bool = True
    storage_dir: str = ".openclaw_memory"
    compression_level: int = 6
    enable_shared_memory: bool = True
    shared_namespace: str = "__global__"
    max_total_memory_bytes: int = 50 * 1024 * 1024
    gc_interval_seconds: float = 300

# --- Base Data Model ---

@dataclass
class MemoryRecord:
    """Atomic unit of memory."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tier: MemoryTier = MemoryTier.EPISODIC
    agent_id: str = ""
    namespace: str = ""
    key: str = ""
    content: Any = None
    summary: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    ttl: float = 0.0
    importance: float = 0.5
    relevance_score: float = 0.0
    parent_id: Optional[str] = None
    linked_ids: List[str] = field(default_factory=list)
    partition_id: Optional[str] = None
    is_deleted: bool = False
    version: int = 1
    _size_bytes: int = 0

    def touch(self):
        self.accessed_at = time.time()
        self.access_count += 1

    def estimated_size(self) -> int:
        if self._size_bytes:
            return self._size_bytes
        self._size_bytes = len(pickle.dumps(self))
        return self._size_bytes

# --- Shared Components ---

class WorkingMemory:
    """Small, fast, bounded working memory (L1 cache)."""
    def __init__(self, capacity: int = 128):
        from collections import OrderedDict
        self.capacity = capacity
        self._store: OrderedDict[str, MemoryRecord] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            if record_id in self._store:
                self._store.move_to_end(record_id)
                rec = self._store[record_id]
                rec.touch()
                return rec
        return None

    def put(self, record: MemoryRecord) -> Optional[MemoryRecord]:
        evicted = None
        with self._lock:
            if record.id in self._store:
                self._store.move_to_end(record.id)
                self._store[record.id] = record
                return None
            if len(self._store) >= self.capacity:
                evicted = self._evict_one()
            self._store[record.id] = record
        return evicted

    def _evict_one(self) -> Optional[MemoryRecord]:
        if not self._store:
            return None
        cutoff = max(1, len(self._store) // 4)
        candidates = list(self._store.items())[:cutoff]
        victim_id = min(candidates, key=lambda x: x[1].importance)[0]
        return self._store.pop(victim_id)

    def recent(self, n: int = 10) -> List[MemoryRecord]:
        with self._lock:
            items = list(self._store.values())
            return items[-n:]

    def __len__(self):
        return len(self._store)

class OpenClawMemory:
    """The main public interface for the memory system."""
    def __init__(
        self,
        agent_id: str = "default",
        config: Optional[MemoryConfig] = None,
        bus: Any = None,
    ):
        from .storage import MicroPartition
        from .index import InvertedIndex, RelevanceEngine
        from collections import OrderedDict
        
        self.agent_id = agent_id
        self.config = config or MemoryConfig()
        self.bus = bus
        
        self.working = WorkingMemory(capacity=self.config.working_memory_capacity)
        self.partition_managers = {} 
        self.inverted_index = InvertedIndex() if self.config.enable_inverted_index else None
        self.relevance = RelevanceEngine(self.config)
        self._id_index: Dict[str, MemoryRecord] = {}
        self._oplog: List[Dict[str, Any]] = []

    def store(
        self,
        key: str,
        content: Any,
        tier: MemoryTier = MemoryTier.EPISODIC,
        importance: float = 0.5,
        tags: Optional[List[str]] = None,
        summary: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        ttl: float = 0.0,
        parent_id: Optional[str] = None,
        linked_ids: Optional[List[str]] = None,
        share: bool = False,
    ) -> MemoryRecord:
        record = MemoryRecord(
            tier=tier,
            agent_id=self.agent_id,
            namespace=self.agent_id,
            key=key,
            content=content,
            summary=summary or (str(content)[:200] if content else ""),
            tags=tags or [],
            metadata=metadata or {},
            importance=importance,
            ttl=ttl,
            parent_id=parent_id,
            linked_ids=linked_ids or [],
        )

        evicted = self.working.put(record)
        if evicted:
            pm = self.partition_managers.get(evicted.tier)
            if pm: pm.insert(evicted)

        pm = self.partition_managers.get(tier)
        if pm: pm.insert(record)

        if self.inverted_index:
            self.inverted_index.add(record)

        self._id_index[record.id] = record

        if share and self.bus:
            self.bus.publish(key, record)

        self._oplog.append({
            "op": MemoryOp.CREATE.value,
            "id": record.id,
            "key": key,
            "tier": tier.name,
            "ts": time.time(),
        })

        return record

    def recall(
        self,
        key: str,
        tier: Optional[MemoryTier] = None,
        limit: int = 10,
    ) -> List[MemoryRecord]:
        results = []
        for rec in self.working.recent(self.config.working_memory_capacity):
            if rec.key == key and (tier is None or rec.tier == tier):
                rec.touch()
                results.append(rec)

        tiers_to_check = [tier] if tier else list(self.partition_managers.keys())
        for t in tiers_to_check:
            pm = self.partition_managers.get(t)
            if pm:
                found = pm.query(key=key, limit=limit - len(results))
                results.extend(found)
                if len(results) >= limit:
                    break

        seen = set()
        unique = []
        for r in results:
            if r.id not in seen:
                seen.add(r.id)
                unique.append(r)
        return unique[:limit]
