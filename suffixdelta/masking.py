"""Turn phrase-index hits into training-slot masks with exact rational weights.

The phrase index records token endpoints in *index* tokenization.  A training
batch uses a possibly different tokenization of the same original text.  An
index hit therefore only becomes a selectable mask when its original-text
range starts on one training-token boundary and stops on another; the hit then
covers a whole, contiguous run of training tokens.

Plans select a fixed number of hits from every phrase group.  Hits selected in
one document may not overlap (touching half-open ranges are fine).  A plan's
relative quality is the product of the rational weights of its hits.  Plans are
ordered deterministically by document key, original start/stop and phrase key,
so changing shards or report order cannot change quantile selection, marginal
probabilities, or delivered weights.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from types import MappingProxyType

from .builder import build
from .documents import Document
from .positions import positions


# ---------------------------------------------------------------------------
# Tokenization streams and documents
# ---------------------------------------------------------------------------

@dataclass(frozen=True, order=True)
class Span:
    """A nonempty half-open range of original text."""

    start: int
    stop: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.stop) is not int:
            raise ValueError('span endpoints must be integers')
        if self.start < 0 or self.stop <= self.start:
            raise ValueError('span must be a nonempty nonnegative range')


def _span(value):
    if isinstance(value, Span):
        return value
    try:
        start, stop = value
    except (TypeError, ValueError):
        raise ValueError('span must be a Span or a start/stop pair') from None
    return Span(start, stop)


def _tokens(value):
    tokens = tuple(value)
    if any(not isinstance(token, str) or not token for token in tokens):
        raise ValueError('tokens must be nonempty strings')
    return tokens


def _version(value):
    if not isinstance(value, str) or not value:
        raise ValueError('tokenization version must be nonempty')
    return value


def _stream(spans, version, width):
    spans = tuple(_span(span) for span in spans)
    version = _version(version)
    if len(spans) != width:
        raise ValueError('every token needs exactly one original-text span')
    cursor = 0
    for span in spans:
        if span.start != cursor:
            raise ValueError('token spans must tile the original text from zero')
        cursor = span.stop
    return spans, version


@dataclass(frozen=True)
class IndexDocument:
    """One document as seen by the phrase index."""

    key: str
    tokens: tuple
    spans: tuple
    version: str

    def __post_init__(self):
        key = self.key
        if not isinstance(key, str) or not key:
            raise ValueError('document key must be nonempty')
        tokens = _tokens(self.tokens)
        spans, version = _stream(self.spans, self.version, len(tokens))
        object.__setattr__(self, 'tokens', tokens)
        object.__setattr__(self, 'spans', spans)
        object.__setattr__(self, 'version', version)

    @property
    def text_length(self):
        return self.spans[-1].stop if self.spans else 0


@dataclass(frozen=True)
class TrainingDocument:
    """One document as tokenized for training."""

    key: str
    tokens: tuple
    spans: tuple
    version: str

    def __post_init__(self):
        key = self.key
        if not isinstance(key, str) or not key:
            raise ValueError('document key must be nonempty')
        tokens = _tokens(self.tokens)
        spans, version = _stream(self.spans, self.version, len(tokens))
        object.__setattr__(self, 'tokens', tokens)
        object.__setattr__(self, 'spans', spans)
        object.__setattr__(self, 'version', version)

    @property
    def text_length(self):
        return self.spans[-1].stop if self.spans else 0


@dataclass(frozen=True)
class MaskCorpus:
    """The same original documents under an index and a training tokenization."""

    index: tuple
    training: tuple

    def __post_init__(self):
        index = tuple(self.index)
        training = tuple(self.training)
        if any(not isinstance(doc, IndexDocument) for doc in index):
            raise ValueError('index documents must be IndexDocument values')
        if any(not isinstance(doc, TrainingDocument) for doc in training):
            raise ValueError('training documents must be TrainingDocument values')
        index_keys = [doc.key for doc in index]
        training_keys = [doc.key for doc in training]
        if len(set(index_keys)) != len(index_keys) or len(set(training_keys)) != len(training_keys):
            raise ValueError('document keys must be unique within each tokenization')
        if set(index_keys) != set(training_keys):
            raise ValueError('index and training tokenizations must cover the same document keys')
        training_by_key = {doc.key: doc for doc in training}
        for doc in index:
            if doc.text_length != training_by_key[doc.key].text_length:
                raise ValueError(f'original-text length differs for {doc.key}')
        object.__setattr__(self, 'index', index)
        object.__setattr__(self, 'training', training)
        object.__setattr__(self, '_training_by_key',
                           MappingProxyType(training_by_key))

    def training_document(self, key):
        return self._training_by_key[key]


# ---------------------------------------------------------------------------
# Phrase groups
# ---------------------------------------------------------------------------

def _positive_fraction(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a rational number')
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, int):
        result = Fraction(value)
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f'{name} must be a rational number') from None
    else:
        raise ValueError(f'{name} must be a Fraction, integer or rational string')
    if result <= 0:
        raise ValueError(f'{name} must be positive')
    return result


@dataclass(frozen=True)
class Phrase:
    """An indexed phrase and its positive rational selection weight."""

    key: str
    tokens: tuple
    weight: Fraction = Fraction(1)

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('phrase key must be nonempty')
        tokens = _tokens(self.tokens)
        if not tokens:
            raise ValueError('phrase must contain at least one token')
        weight = _positive_fraction(self.weight, 'phrase weight')
        object.__setattr__(self, 'tokens', tokens)
        object.__setattr__(self, 'weight', weight)


@dataclass(frozen=True)
class PhraseGroup:
    """A group of phrases with a whole-batch quota of selected hits."""

    key: str
    phrases: tuple
    quota: int

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('phrase group key must be nonempty')
        phrases = tuple(self.phrases)
        if any(not isinstance(phrase, Phrase) for phrase in phrases):
            raise ValueError('phrase groups contain Phrase values')
        if type(self.quota) is not int or self.quota < 0:
            raise ValueError('quota must be a nonnegative integer')
        keys = [phrase.key for phrase in phrases]
        if len(set(keys)) != len(keys):
            raise ValueError('phrase keys must be unique within a group')
        object.__setattr__(self, 'phrases', phrases)

    def phrase(self, key):
        for phrase in self.phrases:
            if phrase.key == key:
                return phrase
        raise KeyError(key)


def _groups(value):
    groups = tuple(value)
    if any(not isinstance(group, PhraseGroup) for group in groups):
        raise ValueError('groups must be PhraseGroup values')
    keys = [group.key for group in groups]
    if len(set(keys)) != len(keys):
        raise ValueError('phrase group keys must be unique')
    phrase_keys = [phrase.key for group in groups for phrase in group.phrases]
    if len(set(phrase_keys)) != len(phrase_keys):
        raise ValueError('phrase keys must be unique across the whole batch')
    return groups


# ---------------------------------------------------------------------------
# Eligible hits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    """One index hit whose original range aligns with training-token boundaries."""

    document: str
    start: int
    stop: int
    group: str
    phrase: str
    weight: Fraction
    index_version: str
    training_version: str
    slots: tuple
    token_start: int
    token_stop: int

    @property
    def order_key(self):
        return (self.document, self.start, self.stop, self.phrase)

    @property
    def token_span(self):
        return (self.token_start, self.token_stop)


def _hit_key(hit):
    return hit.order_key


def _boundaries(document):
    starts = {span.start: number for number, span in enumerate(document.spans)}
    stops = {span.stop: number for number, span in enumerate(document.spans)}
    return starts, stops


def collect_hits(corpus, groups, documents=None):
    """Collect every eligible hit, leaving index and training tokens in place.

    ``documents`` restricts the station-local work to a set of document keys.
    The returned records contain only ranges, versions and rational weights,
    not original tokens, so they can be merged across stations exactly.
    """
    if not isinstance(corpus, MaskCorpus):
        raise ValueError('corpus must be a MaskCorpus')
    groups = _groups(groups)
    training_by_key = {doc.key: doc for doc in corpus.training}
    if documents is None:
        selected = set(training_by_key)
    else:
        selected = set(documents)
        if not selected <= training_by_key.keys():
            raise ValueError('unknown document restriction')
    index_documents = [doc for doc in corpus.index if doc.key in selected]
    index = build(Document(doc.key, doc.tokens) for doc in index_documents)
    index_by_key = {doc.key: doc for doc in index_documents}
    boundaries = {key: _boundaries(doc) for key, doc in training_by_key.items()}
    hits = []
    for group in groups:
        for phrase in group.phrases:
            for hit in positions(index, phrase.tokens):
                index_document = index_by_key[hit.document]
                if hit.stop > len(index_document.spans):
                    raise ValueError('index hit exceeds the index tokenization')
                original_start = index_document.spans[hit.start].start
                original_stop = index_document.spans[hit.stop - 1].stop
                training = training_by_key[hit.document]
                starts, stops = boundaries[hit.document]
                first = starts.get(original_start)
                last = stops.get(original_stop)
                if first is None or last is None or last < first:
                    continue
                slots = training.spans[first:last + 1]
                if slots[0].start != original_start or slots[-1].stop != original_stop:
                    continue
                hits.append(Hit(hit.document, original_start, original_stop,
                                group.key, phrase.key, phrase.weight,
                                index_document.version, training.version,
                                slots, first, last + 1))
    hits.sort(key=_hit_key)
    return tuple(hits)


def _conflict(left, right):
    return (left.document == right.document and left.start < right.stop
            and right.start < left.stop)


def _disjoint(hits):
    ordered = sorted(hits, key=lambda h: (h.document, h.start, h.stop))
    return all(not _conflict(a, b) for a, b in zip(ordered, ordered[1:])
               if a.document == b.document)


# ---------------------------------------------------------------------------
# Planned masks
# ---------------------------------------------------------------------------

class MaskingInfeasible(ValueError):
    """No legal plan satisfies the requested groups and quotas."""

    def __init__(self, reasons):
        self.reasons = tuple(reasons)
        if not self.reasons:
            self.reasons = ('no legal masking plan',)
        super().__init__('; '.join(self.reasons))


class PlanSpaceLimit(ValueError):
    """The legal plan space is too large to enumerate exactly."""


@dataclass(frozen=True)
class Mask:
    """One masked training token: original range and contribution weight.

    The contribution weight is the reciprocal of the position's exact
    marginal mask probability, so the position's expected contribution is
    one.  It is *not* the phrase weight used for plan quality.
    """

    document: str
    version: str
    start: int
    stop: int
    contribution: Fraction

    def __post_init__(self):
        if not isinstance(self.document, str) or not self.document:
            raise ValueError('mask document must be nonempty')
        _version(self.version)
        if (type(self.start) is not int or type(self.stop) is not int
                or self.start < 0 or self.stop <= self.start):
            raise ValueError('mask must be a nonempty nonnegative range')
        contribution = _positive_fraction(self.contribution, 'mask contribution')
        object.__setattr__(self, 'contribution', contribution)

    @property
    def key(self):
        return (self.document, self.version, self.start, self.stop)

    @property
    def range_key(self):
        return (self.document, self.start, self.stop)


def _positions(hit):
    return tuple((hit.document, hit.training_version, span.start, span.stop)
                 for span in hit.slots)


@dataclass(frozen=True)
class Plan:
    """One legal selection of hits; quality is the product of hit weights."""

    hits: tuple
    quality: Fraction

    def __post_init__(self):
        if not isinstance(self.quality, Fraction) or self.quality <= 0:
            raise ValueError('plan quality must be a positive rational')

    @property
    def order_key(self):
        return tuple(sorted(hit.order_key for hit in self.hits))

    @property
    def positions(self):
        """Masked training positions as ``(document, version, start, stop)``."""
        return tuple(position for hit in sorted(self.hits, key=_hit_key)
                     for position in _positions(hit))


@dataclass(frozen=True)
class MarginalPosition:
    """A maskable training position with its exact marginal and weight."""

    document: str
    version: str
    start: int
    stop: int
    probability: Fraction
    weight: Fraction

    def __post_init__(self):
        if not isinstance(self.probability, Fraction):
            raise ValueError('marginal probability must be rational')
        if not 0 < self.probability <= 1:
            raise ValueError('marginal probability must be in (0, 1]')
        if self.probability * self.weight != 1:
            raise ValueError('weight must be the reciprocal of the marginal')

    @property
    def key(self):
        return (self.document, self.version, self.start, self.stop)

    @property
    def range_key(self):
        return (self.document, self.start, self.stop)

    def masked(self, plan):
        return (self.document, self.version, self.start, self.stop) in plan.positions


@dataclass(frozen=True)
class AppliedSlot:
    """A slot as recorded by the data loader: document, version, range, weight."""

    document: str
    version: str
    start: int
    stop: int
    weight: Fraction

    def __post_init__(self):
        if not isinstance(self.document, str) or not self.document:
            raise ValueError('slot document must be nonempty')
        _version(self.version)
        if (type(self.start) is not int or type(self.stop) is not int
                or self.start < 0 or self.stop <= self.start):
            raise ValueError('slot must be a nonempty nonnegative range')
        weight = _positive_fraction(self.weight, 'slot weight')
        object.__setattr__(self, 'weight', weight)

    @property
    def key(self):
        return (self.document, self.version, self.start, self.stop)

    @property
    def range_key(self):
        return (self.document, self.start, self.stop)


@dataclass(frozen=True)
class StationDelivery:
    """A station's maskable positions and the masks chosen for this batch."""

    documents: tuple
    plan: Plan
    positions: tuple

    def masks(self, documents=None):
        """The masks this plan actually applies, with contribution weights."""
        return tuple(Mask(slot.document, slot.version, slot.start, slot.stop,
                          slot.weight)
                     for slot in self.positions
                     if (documents is None or slot.document in documents)
                     and slot.masked(self.plan))

    def slot(self, document, start, stop, version=None):
        for slot in self.positions:
            if slot.range_key == (document, start, stop):
                if version is None or slot.version == version:
                    return slot
        return None


def _validate_hits(hits, groups):
    groups_by_key = {group.key: group for group in groups}
    for hit in hits:
        if not isinstance(hit, Hit):
            raise ValueError('hits must be Hit values')
        group = groups_by_key.get(hit.group)
        if group is None:
            raise ValueError(f'unknown phrase group in hit: {hit.group}')
        if hit.phrase not in {phrase.key for phrase in group.phrases}:
            raise ValueError(f'phrase {hit.phrase} is not in group {hit.group}')
        phrase = group.phrase(hit.phrase)
        if hit.weight != phrase.weight:
            raise ValueError('hit weight does not match its phrase')
        _version(hit.training_version)
        _version(hit.index_version)
        if tuple(_span(span) for span in hit.slots) != tuple(hit.slots):
            raise ValueError('hit slots must be Span values')
        if not hit.slots:
            raise ValueError('a hit must cover at least one training token')
        if hit.stop - hit.start != sum(span.stop - span.start for span in hit.slots):
            raise ValueError('hit slots must tile the hit range')
    seen = set()
    for hit in hits:
        identity = (hit.document, hit.start, hit.stop, hit.phrase)
        if identity in seen:
            raise ValueError('duplicate hit record')
        seen.add(identity)
    return groups_by_key


def _enumerate(hits, groups, max_plans):
    by_group = {group.key: [] for group in groups}
    for hit in hits:
        by_group[hit.group].append(hit)
    reasons = []
    options = []
    for group in groups:
        pool = sorted(by_group[group.key], key=_hit_key)
        if group.quota == 0:
            options.append(((),))
            continue
        if len(pool) < group.quota:
            reasons.append(f'group {group.key}: {len(pool)} eligible hits for quota {group.quota}')
            options.append(())
            continue
        combos = tuple(combo for combo in combinations(pool, group.quota)
                       if _disjoint(combo))
        if not combos:
            reasons.append(f'group {group.key}: every quota-sized selection overlaps')
        options.append(combos)
    if reasons:
        raise MaskingInfeasible(reasons)

    plans = []
    chosen = []

    def visit(number):
        if number == len(options):
            if len(plans) >= max_plans:
                raise PlanSpaceLimit(
                    f'legal plan space exceeds {max_plans}; raise max_plans')
            hits_in_plan = tuple(sorted(chosen, key=_hit_key))
            quality = Fraction(1)
            for hit in hits_in_plan:
                quality *= hit.weight
            plans.append(Plan(hits_in_plan, quality))
            return
        for combo in options[number]:
            if any(_conflict(hit, other) for hit in combo for other in chosen):
                continue
            chosen.extend(combo)
            visit(number + 1)
            del chosen[len(chosen) - len(combo):]

    visit(0)
    if not plans:
        raise MaskingInfeasible(
            ['no selection satisfies document non-overlap across all groups'])
    plans.sort(key=lambda plan: plan.order_key)
    return tuple(plans)


@dataclass(frozen=True)
class PlanSet:
    """Every legal plan, with exact quality-weighted selection and marginals."""

    plans: tuple
    total_quality: Fraction

    def __post_init__(self):
        if not self.plans:
            raise ValueError('a plan set needs at least one plan')
        total = Fraction(0)
        for plan in self.plans:
            if not isinstance(plan, Plan):
                raise ValueError('plans must be Plan values')
            total += plan.quality
        if total != self.total_quality or total <= 0:
            raise ValueError('plan qualities do not sum to total quality')

    @classmethod
    def from_hits(cls, hits, groups, *, max_plans=200000):
        groups = _groups(groups)
        if type(max_plans) is not int or max_plans < 1:
            raise ValueError('max_plans must be a positive integer')
        hits = tuple(sorted(hits, key=_hit_key))
        _validate_hits(hits, groups)
        plans = _enumerate(hits, groups, max_plans)
        return cls(plans, sum((plan.quality for plan in plans), Fraction(0)))

    @classmethod
    def from_shards(cls, shards, groups, *, max_plans=200000):
        return cls.from_hits(merge_shards(shards), groups, max_plans=max_plans)

    def probability(self, plan):
        if plan not in self.plans:
            raise ValueError('plan is not part of this plan set')
        return plan.quality / self.total_quality

    def choose(self, quantile):
        """Select by rational quantile in [0, 1).

        Segment *n* owns the half-open quality interval ending just before its
        cumulative total, so an exact boundary belongs to the later segment.
        """
        quantile = _quantile(quantile)
        target = quantile * self.total_quality
        cumulative = Fraction(0)
        for plan in self.plans:
            cumulative += plan.quality
            if cumulative > target:
                return plan
        return self.plans[-1]

    def marginals(self):
        totals = {}
        for plan in self.plans:
            probability = plan.quality / self.total_quality
            for key in plan.positions:
                totals[key] = totals.get(key, Fraction(0)) + probability
        return tuple(MarginalPosition(document, version, start, stop,
                                      totals[(document, version, start, stop)],
                                      Fraction(1) / totals[(document, version,
                                                            start, stop)])
                     for (document, version, start, stop) in sorted(totals))

    def marginal(self, document, start, stop, version=None):
        for slot in self.marginals():
            if slot.range_key == (document, start, stop):
                if version is None or slot.version == version:
                    return slot
        return None

    def delivery(self, plan, documents=None):
        if plan not in self.plans:
            raise ValueError('plan is not part of this plan set')
        positions = self.marginals()
        if documents is None:
            names = tuple(sorted({slot.document for slot in positions}))
        else:
            names = tuple(documents)
            if not set(names) <= {slot.document for slot in positions}:
                raise ValueError('unknown delivery document')
            positions = tuple(slot for slot in positions if slot.document in set(names))
        positions = tuple(sorted(positions, key=lambda s: (s.document, s.start, s.stop, s.version)))
        return StationDelivery(names, plan, positions)


def _quantile(value):
    if isinstance(value, bool):
        raise ValueError('quantile must be a rational in [0, 1)')
    if isinstance(value, Fraction):
        quantile = value
    elif isinstance(value, int):
        quantile = value
    elif isinstance(value, str):
        try:
            quantile = Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise ValueError('quantile must be a rational in [0, 1)') from None
    else:
        raise ValueError('quantile must be a Fraction, integer or rational string')
    if not 0 <= quantile < 1:
        raise ValueError('quantile must be in [0, 1)')
    return quantile


def plan_set(hits, groups, *, max_plans=200000):
    """Build every legal plan from eligible, station-local hit records."""
    return PlanSet.from_hits(hits, groups, max_plans=max_plans)


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shard:
    """One station's documents and the eligible hit records it computed."""

    name: str
    documents: tuple
    hits: tuple

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('shard name must be nonempty')
        documents = tuple(self.documents)
        if any(not isinstance(key, str) or not key for key in documents):
            raise ValueError('shard document keys must be nonempty strings')
        if len(set(documents)) != len(documents):
            raise ValueError('shard documents must be unique')
        hits = tuple(self.hits)
        if any(not isinstance(hit, Hit) for hit in hits):
            raise ValueError('shard hits must be Hit values')
        if any(hit.document not in documents for hit in hits):
            raise ValueError('a shard may only report its own documents')
        object.__setattr__(self, 'documents', documents)
        object.__setattr__(self, 'hits', hits)


def shard(corpus, groups, name, documents):
    """Collect one station's hit records without moving original tokens."""
    documents = tuple(documents)
    return Shard(name, documents, collect_hits(corpus, groups, documents))


def merge_shards(shards):
    """Merge station reports order-independently, rejecting overlap."""
    shards = tuple(shards)
    if any(not isinstance(part, Shard) for part in shards):
        raise ValueError('expected Shard values')
    names, documents, merged = set(), set(), []
    for part in shards:
        if part.name in names:
            raise ValueError(f'duplicate shard name: {part.name}')
        names.add(part.name)
        if documents & set(part.documents):
            raise ValueError('shard document sets must be disjoint')
        documents.update(part.documents)
        merged.extend(part.hits)
    merged.sort(key=_hit_key)
    seen = set()
    for hit in merged:
        identity = (hit.document, hit.start, hit.stop, hit.phrase)
        if identity in seen:
            raise ValueError('duplicate hit across shard reports')
        seen.add(identity)
    return tuple(merged)
