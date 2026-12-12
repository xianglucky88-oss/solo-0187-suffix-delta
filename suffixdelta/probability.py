"""Exact leave-one-out conditional token probabilities over received windows.

The model fixes a declared vocabulary, an unknown-token mapping, an integer
context length ``n`` and a strictly positive rational additive smoothing mass
``alpha``.  A token outside the vocabulary is replaced by the declared unknown
token.  For a context ``c`` and token ``w`` the additive estimate is

    p(w | c) = (count(c, w) + alpha) / (count(c) + alpha * |V|)

Every count is an integer, so each delivered probability is an exact
:class:`fractions.Fraction`.

For one complete target document the reference corpus is every other
*complete, conflict-free* document.  Pending documents are not part of that
reference yet, but every evaluable position also receives an exact interval:
the minimum and maximum probability reachable if every pending document were
completed from the declared vocabulary and then added to the leave-one-out
reference.  A completion assigns exactly one token to every unknown source
position, so an unknown position shared by overlapping windows keeps the same
token in every context.  Rejected documents never take part.

The batch perplexity is the equal-weight geometric mean over every evaluable
position and is computed with 70 decimal digits, far tighter than one part in
a billion.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

from .windows import COMPLETE, PENDING, merge_windows

PRECISION = 70

_CONTEXT_ALIASES = {'context', 'n', 'context_length', 'left_context', 'order'}
_ALPHA_ALIASES = {'alpha', 'smoothing', 'smoothing_mass', 'additive'}
_VOCAB_ALIASES = {'vocabulary', 'vocab', 'tokens', 'symbols'}
_UNKNOWN_ALIASES = {'unknown', 'unknown_token', 'unk', 'oov'}


# --------------------------------------------------------------------------- #
# Argument handling
# --------------------------------------------------------------------------- #

def rational(value):
    """Coerce ``value`` to a strictly positive :class:`Fraction`."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError('a rational must be a (numerator, denominator) pair')
        value = Fraction(value[0], value[1])
    try:
        result = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError('smoothing mass must be a rational number') from error
    if result <= 0:
        raise ValueError('smoothing mass must be strictly positive')
    return result


def declared_vocabulary(tokens, unknown):
    """Return ``(vocabulary, unknown)`` with the unknown token included once."""
    if not isinstance(unknown, str) or not unknown:
        raise ValueError('the unknown token must be a nonempty string')
    if isinstance(tokens, str) or not hasattr(tokens, '__iter__'):
        raise ValueError('vocabulary must be an iterable of nonempty string tokens')
    vocabulary = []
    for token in tokens:
        if not isinstance(token, str) or not token:
            raise ValueError('vocabulary tokens must be nonempty strings')
        if token not in vocabulary:
            vocabulary.append(token)
    if unknown not in vocabulary:
        vocabulary.append(unknown)
    return tuple(vocabulary), unknown


def fold(token, vocabulary, unknown):
    """Map a token outside the declared vocabulary onto the unknown token."""
    return token if token in vocabulary else unknown


def _fold(tokens, vocabulary, unknown):
    return tuple(fold(token, vocabulary, unknown) for token in tokens)


def _pick(options, names, default, label):
    found = [name for name in names if name in options]
    if len(found) > 1:
        raise ValueError(f'{label} was given more than once')
    return options.pop(found[0]) if found else default


# --------------------------------------------------------------------------- #
# Counts in a fixed document
# --------------------------------------------------------------------------- #

def _counts(tokens, context):
    """``(pairs, totals)`` for every ``(left context, token)`` of one document."""
    pairs, totals = Counter(), Counter()
    for end in range(context, len(tokens)):
        prefix = tokens[end - context:end]
        totals[prefix] += 1
        pairs[(prefix, tokens[end])] += 1
    return pairs, totals


# --------------------------------------------------------------------------- #
# Exact completion bounds for pending documents
# --------------------------------------------------------------------------- #

def _class_of(token, wanted_context, wanted_token):
    """Positions of ``wanted_context`` that ``token`` occupies, plus a flag.

    Two tokens with the same class are interchangeable for every count this
    document can contribute, because the only comparisons ever made are
    against ``wanted_context`` and ``wanted_token``.
    """
    seats = frozenset(i for i, value in enumerate(wanted_context) if value == token)
    return (seats, token == wanted_token)


def _available_classes(vocabulary, wanted_context, wanted_token):
    classes = {_class_of(token, wanted_context, wanted_token) for token in vocabulary}
    return tuple(sorted(classes, key=lambda item: (tuple(sorted(item[0])), item[1])))


def _window_matches(window):
    """Whether a class window spells the wanted context exactly."""
    return all(position in cls[0] for position, cls in enumerate(window))


def _prune(pairs):
    """Keep the Pareto frontier for both maximising and minimising ``a / b``.

    A pair is dropped only when another pair has both ``a`` at least as large
    and ``b`` at most as large, and a third has both ``a`` at most as small and
    ``b`` at least as large.  Such a pair can never be extremal, even after a
    common increment is added.  Keeping the union of the two frontiers is
    therefore exact for minimum and maximum alike.
    """
    points = sorted(set(pairs))
    keep = set()
    best = None
    for a, b in reversed(points):
        if best is None or b < best:
            keep.add((a, b))
            best = b
    best = None
    for a, b in points:
        if best is None or b > best:
            keep.add((a, b))
            best = b
    return keep


def _add_frontiers(left, right):
    return _prune((a1 + a2, b1 + b2) for a1, b1 in left for a2, b2 in right)


def completion_frontier(tokens, vocabulary, wanted_context, wanted_token):
    """Exact ``(pairs, contexts)`` totals over every completion of a document.

    ``tokens`` holds ``None`` at each unknown source position; those positions
    are completed from ``vocabulary``.  ``pairs`` counts occurrences of
    ``wanted_context`` followed by ``wanted_token`` and ``contexts`` counts
    occurrences of ``wanted_context``.  The returned set is the Pareto
    frontier used by both the minimum and the maximum.
    """
    n = len(wanted_context)
    available = _available_classes(vocabulary, wanted_context, wanted_token)
    options = [available if token is None else (_class_of(token, wanted_context, wanted_token),)
               for token in tokens]

    states = {(): {(0, 0)}}
    for position, choices in enumerate(options):
        complete = position >= n
        updated = defaultdict(set)
        for window, frontier in states.items():
            matches = complete and _window_matches(window)
            for cls in choices:
                a_add = int(matches and cls[1])
                b_add = int(matches)
                next_window = (window + (cls,))[-n:] if n else ()
                target = updated[next_window]
                for a, b in frontier:
                    target.add((a + a_add, b + b_add))
        states = {window: _prune(frontier) for window, frontier in updated.items()}

    merged = set()
    for frontier in states.values():
        merged |= frontier
    return _prune(merged)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PositionResult:
    """One evaluable target position with its current probability and bounds."""

    document: str
    position: int
    token: str
    context: tuple
    probability: Fraction
    lower: Fraction
    upper: Fraction
    pair_count: int
    context_count: int

    @property
    def minimum(self):
        return self.lower

    @property
    def maximum(self):
        return self.upper

    @property
    def interval(self):
        return self.lower, self.upper

    @property
    def uncertainty(self):
        """How far completion of the pending documents can move this value."""
        return self.upper - self.lower

    @property
    def may_change(self):
        return self.lower != self.upper

    def as_dict(self):
        return {'document': self.document, 'position': self.position, 'token': self.token,
                'context': self.context, 'probability': self.probability,
                'lower': self.lower, 'upper': self.upper,
                'pair_count': self.pair_count, 'context_count': self.context_count,
                'may_change': self.may_change}


@dataclass(frozen=True)
class DocumentResult:
    """All evaluable positions of one complete target document."""

    key: str
    tokens: tuple
    positions: tuple
    reference: tuple
    perplexity: Decimal | None
    joint_probability: Fraction | None

    @property
    def count(self):
        return len(self.positions)

    @property
    def may_change(self):
        return any(position.may_change for position in self.positions)

    @property
    def changeable(self):
        return tuple(position for position in self.positions if position.may_change)

    def as_dict(self):
        return {'key': self.key, 'tokens': self.tokens,
                'positions': tuple(position.as_dict() for position in self.positions),
                'reference': self.reference,
                'perplexity': None if self.perplexity is None else self.perplexity,
                'joint_probability': self.joint_probability,
                'changeable': len(self.changeable)}


@dataclass(frozen=True)
class Evaluation:
    """Batch report over a canonically merged window set."""

    vocabulary: tuple
    unknown: str
    context: int
    alpha: Fraction
    documents: tuple
    reference: tuple
    pending: tuple
    rejected: tuple
    position_count: int
    perplexity: Decimal | None
    joint_probability: Fraction | None

    @property
    def probabilities(self):
        return tuple(position for document in self.documents for position in document.positions)

    @property
    def intervals(self):
        return tuple((position.document, position.position, position.lower, position.upper)
                     for position in self.probabilities)

    @property
    def empty(self):
        return not self.position_count

    @property
    def complete_documents(self):
        return self.reference

    @property
    def pending_documents(self):
        return self.pending

    @property
    def rejected_documents(self):
        return self.rejected

    @property
    def references(self):
        return {document.key: document.reference for document in self.documents}

    @property
    def changed_positions(self):
        """Positions whose current probability can move once pending windows land."""
        return tuple(position for position in self.probabilities if position.may_change)

    @property
    def may_change(self):
        return bool(self.changed_positions)

    @property
    def changeable(self):
        return len(self.changed_positions)

    @property
    def max_shift(self):
        """The largest probability change any completion can cause."""
        return max((position.uncertainty for position in self.changed_positions), default=Fraction(0))

    @property
    def shifted(self):
        """Keys of the positions that can still move."""
        return {f'{position.document}:{position.position}' for position in self.changed_positions}

    @property
    def perplexity_value(self):
        return None if self.perplexity is None else float(self.perplexity)

    def document(self, key):
        for document in self.documents:
            if document.key == key:
                return document
        raise KeyError(key)

    def as_dict(self):
        return {'vocabulary': self.vocabulary, 'unknown': self.unknown,
                'context': self.context, 'alpha': self.alpha,
                'documents': tuple(document.as_dict() for document in self.documents),
                'reference': self.reference, 'pending': self.pending,
                'rejected': self.rejected, 'position_count': self.position_count,
                'perplexity': None if self.perplexity is None else self.perplexity,
                'joint_probability': self.joint_probability,
                'empty': self.empty, 'changeable': self.changeable,
                'max_shift': self.max_shift}


def _perplexity(probabilities):
    """Equal-weight perplexity and the exact joint probability."""
    if not probabilities:
        return None, None
    product = Fraction(1)
    for probability in probabilities:
        product *= probability
    with localcontext() as scope:
        scope.prec = PRECISION
        total = Decimal(0)
        for probability in probabilities:
            total += Decimal(probability.numerator).ln() - Decimal(probability.denominator).ln()
        perplexity = (-(total / Decimal(len(probabilities)))).exp()
    return perplexity, product


# --------------------------------------------------------------------------- #
# Evaluation driver
# --------------------------------------------------------------------------- #

def evaluate(windows, vocabulary=None, unknown=None, context=1, alpha=1, **options):
    """Evaluate every complete document in a merged window set.

    ``windows`` is any iterable of window observations or a merged window set.
    ``vocabulary`` is the fixed declared token vocabulary, ``unknown`` the
    declared unknown token, ``context`` the nonnegative integer left-context
    length and ``alpha`` the strictly positive rational smoothing mass.
    Alternative keyword names such as ``n``, ``smoothing`` or ``vocab`` are
    accepted for convenience.
    """
    vocabulary = _pick(options, _VOCAB_ALIASES, vocabulary, 'vocabulary')
    unknown = _pick(options, _UNKNOWN_ALIASES, unknown, 'unknown token')
    context = _pick(options, _CONTEXT_ALIASES, context, 'context length')
    alpha = _pick(options, _ALPHA_ALIASES, alpha, 'smoothing mass')
    if options:
        raise ValueError(f'unknown options: {sorted(options)}')
    if type(context) is not int or context < 0:
        raise ValueError('context length must be a nonnegative integer')
    if vocabulary is None:
        raise ValueError('a declared vocabulary is required')
    vocabulary, unknown = declared_vocabulary(vocabulary, unknown)
    alpha = rational(alpha)
    merged = merge_windows(windows)
    width = len(vocabulary)

    complete_tokens = {}
    for document in merged.documents:
        if document.status == COMPLETE:
            complete_tokens[document.key] = _fold(document.tokens, vocabulary, unknown)
    pending_tokens = {}
    for document in merged.documents:
        if document.status == PENDING:
            pending_tokens[document.key] = tuple(None if token is None
                                                 else fold(token, vocabulary, unknown)
                                                 for token in document.tokens)

    per_document = {key: _counts(tokens, context)
                    for key, tokens in complete_tokens.items()}
    cache, combined, results = {}, {}, []

    def pending_increments(key, wanted_context, wanted_token):
        signature = (key, wanted_context, wanted_token)
        if signature not in cache:
            cache[signature] = completion_frontier(pending_tokens[key], vocabulary,
                                                   wanted_context, wanted_token)
        return cache[signature]

    def incremented(wanted_context, wanted_token):
        signature = (wanted_context, wanted_token)
        if signature not in combined:
            frontier = {(0, 0)}
            for key in sorted(pending_tokens):
                frontier = _add_frontiers(frontier,
                                          pending_increments(key, wanted_context, wanted_token))
            combined[signature] = frontier
        return combined[signature]

    keys = sorted(complete_tokens)
    for key in keys:
        tokens = complete_tokens[key]
        reference = tuple(other for other in keys if other != key)
        base_pairs, base_totals = Counter(), Counter()
        for other in reference:
            document_pairs, document_totals = per_document[other]
            base_pairs.update(document_pairs)
            base_totals.update(document_totals)
        positions = []
        for position in range(context, len(tokens)):
            wanted_context = tokens[position - context:position]
            wanted_token = tokens[position]
            pair_count = base_pairs[(wanted_context, wanted_token)]
            context_count = base_totals[wanted_context]
            probability = Fraction(pair_count + alpha) / (context_count + alpha * width)
            frontier = incremented(wanted_context, wanted_token)
            limits = [Fraction(pair_count + a + alpha) / (context_count + b + alpha * width)
                      for a, b in frontier]
            positions.append(PositionResult(key, position, wanted_token, tuple(wanted_context),
                                            probability, min(limits), max(limits),
                                            pair_count, context_count))
        document_perplexity, joint = _perplexity([item.probability for item in positions])
        results.append(DocumentResult(key, tokens, tuple(positions), reference,
                                      document_perplexity, joint))

    all_positions = [item.probability for document in results for item in document.positions]
    perplexity, joint = _perplexity(all_positions)
    return Evaluation(vocabulary, unknown, context, alpha, tuple(results),
                      tuple(keys), merged.pending, merged.rejected,
                      len(all_positions), perplexity, joint)


leave_one_out = evaluate
evaluate_windows = evaluate
probability_report = evaluate
