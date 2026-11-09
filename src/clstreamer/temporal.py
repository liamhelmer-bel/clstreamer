"""Deterministic event replay and bounded, overlapping entity histories."""
from collections import OrderedDict, deque
from dataclasses import dataclass
import heapq


@dataclass(frozen=True)
class Event:
    row_id: int
    timestamp: float
    text: str
    keys: tuple[tuple[str, str], ...]


class EntityState:
    """Return prior snapshots, then retain the current event for the next observation."""
    def __init__(self, max_contexts=20000, max_events=32, ttl=172800):
        if max_contexts < 1 or max_events < 1 or ttl < 0:
            raise ValueError('State capacities must be positive and TTL nonnegative')
        self.max_contexts, self.max_events, self.ttl = max_contexts, max_events, ttl
        self.contexts = OrderedDict()
        self.last_timestamp = float('-inf')
        self.evictions = 0

    def observe(self, event):
        if event.timestamp < self.last_timestamp:
            raise ValueError('Events must be replayed in timestamp order')
        self.last_timestamp = event.timestamp
        while self.contexts:
            key, state = next(iter(self.contexts.items()))
            if event.timestamp - state['last'] <= self.ttl:
                break
            self.contexts.pop(key)
            self.evictions += 1
        prior = {}
        for key in dict.fromkeys(event.keys):
            state = self.contexts.pop(key, None)
            if state is None:
                state = {'events': deque(maxlen=self.max_events), 'seen': 0,
                         'first': event.timestamp, 'last': event.timestamp}
            history = list(state['events'])
            prior[key] = {'events': history, 'seen': state['seen'],
                          'age': event.timestamp - state['first'],
                          'gap': event.timestamp - state['last']}
            state['events'].append(event)
            state['seen'] += 1
            state['last'] = event.timestamp
            self.contexts[key] = state
        while len(self.contexts) > self.max_contexts:
            self.contexts.popitem(last=False)
            self.evictions += 1
        return prior


def replay(events, lateness=0):
    """Order bounded-late arrivals; reject arrivals older than the emitted watermark."""
    if lateness < 0:
        raise ValueError('Lateness must be nonnegative')
    heap, greatest, emitted = [], float('-inf'), float('-inf')
    for arrival, event in enumerate(events):
        if event.timestamp < emitted:
            raise ValueError('Event arrived behind the emitted watermark')
        greatest = max(greatest, event.timestamp)
        heapq.heappush(heap, (event.timestamp, arrival, event))
        while heap and heap[0][0] <= greatest - lateness:
            emitted, _, ready = heapq.heappop(heap)
            yield ready
    while heap:
        _, _, ready = heapq.heappop(heap)
        yield ready


def evidence(prior, namespace, limit=12):
    """Deduplicate overlapping entity views without adding future events."""
    found = {event.row_id: event for key, state in prior.items() if key[0] == namespace
             for event in state['events']}
    return sorted(found.values(), key=lambda e: (e.timestamp, e.row_id))[-limit:]
