import math
import hashlib
import pickle
import zlib
import time
from typing import Dict, List, Optional, Iterator, Callable
from collections import OrderedDict
from .core import MemoryRecord, MemoryTier, MemoryConfig

class BloomFilter:
    """
    Space-efficient probabilistic set. Used to skip partitions that
    definitely don't contain a key, avoiding unnecessary I/O.
    """

    def __init__(self, expected_items: int = 10_000, fp_rate: float = 0.01):
        self.size = self._optimal_size(expected_items, fp_rate)
        self.hash_count = self._optimal_hashes(self.size, expected_items)
        self.bit_array = bytearray(math.ceil(self.size / 8))
        self.item_count = 0

    @staticmethod
    def _optimal_size(n: int, p: float) -> int:
        return max(64, int(-(n * math.log(p)) / (math.log(2) ** 2)))

    @staticmethod
    def _optimal_hashes(m: int, n: int) -> int:
        return max(1, int((m / max(n, 1)) * math.log(2)))

    def _hashes(self, item: str) -> List[int]:
        h1 = int(hashlib.md5(item.encode()).hexdigest(), 16)
        h2 = int(hashlib.sha1(item.encode()).hexdigest(), 16)
        return [(h1 + i * h2) % self.size for i in range(self.hash_count)]

    def add(self, item: str):
        for pos in self._hashes(item):
            self.bit_array[pos // 8] |= 1 << (pos % 8)
        self.item_count += 1

    def __contains__(self, item: str) -> bool:
        return all(
            self.bit_array[pos // 8] & (1 << (pos % 8))
            for pos in self._hashes(item)
        )

    def estimated_fp_rate(self) -> float:
        if self.item_count == 0:
            return 0.0
        return (1 - math.exp(-self.hash_count * self.item_count / self.size)
                ) ** self.hash_count

class ZoneMap:
    """
    Snowflake-style zone map: stores min/max of key columns per
    micro-partition so the query engine can *prune* entire partitions
    without scanning them.
    """
    def __init__(self, partition_id: str = ""):
        self.partition_id = partition_id
        self.record_count = 0
        self.size_bytes = 0
        self.ts_min = float("inf")
        self.ts_max = float("-inf")
        self.imp_min = 1.0
        self.imp_max = 0.0
        self.key_min = ""
        self.key_max = ""
        self.tags = set()
        self.tier = None

    def update(self, rec: MemoryRecord):
        self.record_count += 1
        self.size_bytes += rec.estimated_size()
        self.ts_min = min(self.ts_min, rec.created_at)
        self.ts_max = max(self.ts_max, rec.created_at)
        self.imp_min = min(self.imp_min, rec.importance)
        self.imp_max = max(self.imp_max, rec.importance)
        if not self.key_min or rec.key < self.key_min:
            self.key_min = rec.key
        if rec.key > self.key_max:
            self.key_max = rec.key
        self.tags.update(rec.tags)
        self.tier = rec.tier

    def might_contain_key(self, key: str) -> bool:
        return self.key_min <= key <= self.key_max

    def overlaps_time_range(self, t_start: float, t_end: float) -> bool:
        return self.ts_min <= t_end and self.ts_max >= t_start

    def overlaps_importance(self, min_imp: float) -> bool:
        return self.imp_max >= min_imp

    def has_any_tag(self, tags: set) -> bool:
        return bool(self.tags & tags)

class MicroPartition:
    """
    An immutable block of MemoryRecords with its own zone map and bloom
    filter. Once sealed, it's never modified — updates create new partitions
    and the old one is marked for GC.
    """

    def __init__(self, partition_id: str, tier: MemoryTier, config: MemoryConfig):
        self.id = partition_id
        self.tier = tier
        self.config = config
        self.records: Dict[str, MemoryRecord] = OrderedDict()
        self.zone_map = ZoneMap(partition_id=partition_id)
        self.bloom = BloomFilter(
            expected_items=config.bloom_expected_items,
            fp_rate=config.bloom_fp_rate,
        ) if config.enable_bloom_filter else None
        self.sealed = False
        self.created_at = time.time()

    @property
    def is_full(self) -> bool:
        return (
            len(self.records) >= self.config.micropartition_max_records
            or self.zone_map.size_bytes >= self.config.micropartition_max_bytes
        )

    def insert(self, record: MemoryRecord) -> bool:
        if self.sealed:
            return False
        record.partition_id = self.id
        self.records[record.id] = record
        self.zone_map.update(record)
        if self.bloom:
            self.bloom.add(record.key)
            for tag in record.tags:
                self.bloom.add(tag)
            self.bloom.add(record.id)
        if self.is_full:
            self.seal()
        return True

    def seal(self):
        self.sealed = True

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        rec = self.records.get(record_id)
        if rec and not rec.is_deleted:
            rec.touch()
            return rec
        return None

    def might_contain(self, key: str) -> bool:
        """Bloom filter pre-check."""
        if self.bloom:
            return key in self.bloom
        return True  # conservative if no bloom

    def scan(
        self,
        predicate: Optional[Callable[[MemoryRecord], bool]] = None,
    ) -> Iterator[MemoryRecord]:
        for rec in self.records.values():
            if rec.is_deleted:
                continue
            if predicate is None or predicate(rec):
                yield rec

    def active_records(self) -> List[MemoryRecord]:
        return [r for r in self.records.values() if not r.is_deleted]

    def compress(self) -> bytes:
        data = pickle.dumps(self.active_records())
        return zlib.compress(data, self.config.compression_level)

    @classmethod
    def decompress(cls, raw: bytes) -> List[MemoryRecord]:
        return pickle.loads(zlib.decompress(raw))

    def __len__(self):
        return sum(1 for r in self.records.values() if not r.is_deleted)
