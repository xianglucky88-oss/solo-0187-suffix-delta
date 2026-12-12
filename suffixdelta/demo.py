"""Show document-safe exact matching and contrast on synthetic token corpora."""
import sys
from fractions import Fraction
from . import Document, build, count, positions, build_fm
from .absent import first_absent
from .cleaned import Sample
from .cohorts import groups
from .common import longest_common
from .complexity import histogram
from .contrast import compare
from .coverage import cover
from .delivery import central, deliver
from .delta import delta
from .discriminator import shortest_unique
from .evalset import eval_set
from .evaluate import Evaluation, evaluate
from .extensions import contexts
from .ngrams import ngrams
from .nonoverlap import nonoverlap
from .repeats import repeats
from .sites import Site, process_site
from .subsequence import corroborate
from .transition_report import statistics
from .verify import direct, valid
from .vocabulary import frequencies
from .windows import ContradictionError, Window
from .positions import Position


def _windowed(document, size, stride):
    if not document.tokens:
        return [Window(document.key, 0, (), 0)]
    return [Window(document.key, start, document.tokens[start:start + size],
                   len(document.tokens))
            for start in range(0, len(document.tokens), stride)]


def _brute(train_documents, eval_documents, min_length, context):
    def substrings(documents):
        found = set()
        for document in documents:
            tokens = document.tokens
            for low in range(len(tokens)):
                for high in range(low + min_length, len(tokens) + 1):
                    found.add(tokens[low:high])
        return found
    eval_subs, train_subs = substrings(eval_documents), substrings(train_documents)
    removed, covered = {}, {}
    for document in train_documents:
        tokens, hit = document.tokens, set()
        for low in range(len(tokens)):
            for high in range(low + min_length, len(tokens) + 1):
                if tokens[low:high] in eval_subs:
                    hit.update(range(low, high))
        removed[document.key] = hit
    for document in eval_documents:
        tokens, hit = document.tokens, set()
        for low in range(len(tokens)):
            for high in range(low + min_length, len(tokens) + 1):
                if tokens[low:high] in train_subs:
                    hit.update(range(low, high))
        covered[document.key] = hit
    samples = []
    for document in train_documents:
        tokens, hit = document.tokens, removed[document.key]
        for position in range(len(tokens)):
            low = max(0, position - context)
            if position not in hit and not any(p in hit for p in range(low, position)):
                samples.append(Sample(document.key, position,
                                      tuple(tokens[low:position]), tokens[position]))
    return removed, covered, tuple(sorted(samples, key=lambda s: (s.document, s.position)))


def dedup():
    eval_documents = (Document('eval-a', tuple('the quick brown fox jumps over'.split())),
                      Document('eval-b', tuple('lazy dog sleeps all day'.split())))
    train_documents = (Document('train-1', tuple('the quick brown fox runs fast now'.split())),
                       Document('train-2', tuple('my lazy dog sleeps all night long'.split())),
                       Document('train-3', tuple('totally fresh tokens here'.split())))
    min_length, context = 3, 2
    evaluation = eval_set(eval_documents)
    reference = central(train_documents, evaluation, min_length, context)
    removed, covered, brute_samples = _brute(train_documents, eval_documents,
                                             min_length, context)
    for document in train_documents:
        kept = set()
        for segment in reference.segments:
            if segment.document == document.key:
                kept.update(range(segment.start, segment.start + len(segment.tokens)))
        assert removed[document.key] == set(range(len(document.tokens))) - kept
    for entry in reference.coverage:
        assert len(entry.positions) == len(set(entry.positions))
        assert set(entry.positions) == covered[entry.document]
    assert reference.samples == brute_samples and not reference.pending
    assert reference.covered == 8 and reference.rate == Fraction(8, 11)

    def loss_fn(state, sample):
        state = state + 1
        return state, Fraction(len(sample.context) + state, len(sample.target) + 1)
    weights = {('train-1', 6): Fraction(3, 2), ('train-3', 0): Fraction(1, 2),
               ('train-3', 2): 2}
    state, total, weight_sum = 0, Fraction(0), Fraction(0)
    for sample in reference.samples:
        state, loss = loss_fn(state, sample)
        weight = weights.get((sample.document, sample.position), Fraction(1))
        total, weight_sum = total + weight * loss, weight_sum + weight
    expected = Evaluation(6, total / weight_sum)
    assert expected.loss == Fraction(513, 560)
    assert evaluate(reference.samples, weights, loss_fn, 0) == expected

    def distributed(layout):
        results = []
        for name, assignment in layout:
            windows = [window for document, size, stride in assignment
                       for window in _windowed(document, size, stride)]
            results.append(process_site(Site(name, windows), evaluation,
                                        min_length, context))
        return deliver(results, evaluation)
    t1, t2, t3 = train_documents
    layouts = [
        (('a1', ((t1, 3, 2), (t3, 3, 2))), ('a2', ((t2, 3, 2),))),
        (('b1', ((t2, 2, 1),)), ('b2', ((t1, 2, 1),)), ('b3', ((t3, 2, 1),))),
        (('c', ((t1, 4, 4), (t2, 4, 4), (t3, 4, 4))),),
        (('d1', ((t1, 3, 2), (t2, 3, 2))), ('d2', ((t1, 3, 2), (t3, 3, 2)))),
    ]
    for layout in layouts:
        delivery = distributed(layout)
        assert delivery == reference
        assert evaluate(delivery.samples, weights, loss_fn, 0) == expected

    partial = _windowed(t1, 2, 2)
    del partial[1]
    pending = deliver((process_site(Site('p', partial), evaluation, min_length, context),),
                      evaluation)
    assert pending.pending == (('train-1', 2, 4),)
    assert [(s.document, s.position) for s in pending.samples] == [('train-1', 0),
                                                                   ('train-1', 1),
                                                                   ('train-1', 6)]
    assert pending.covered == 0

    for bad in ((Window('train-1', 0, ('the', 'quick', 'brown'), 7),
                 Window('train-1', 2, ('green', 'fox', 'runs'), 7)),
                (Window('train-1', 0, ('the',), 7), Window('train-1', 1, ('quick',), 8))):
        try:
            process_site(Site('x', bad), evaluation, min_length, context)
        except ContradictionError:
            pass
        else:
            raise AssertionError('contradictory windows were delivered')
    try:
        deliver((process_site(Site('r1', _windowed(t1, 3, 2)), evaluation,
                              min_length, context),
                 process_site(Site('r2', [Window('train-1', 0, ('altered', 'quick', 'brown'), 7)]),
                              evaluation, min_length, context)), evaluation)
    except ContradictionError:
        pass
    else:
        raise AssertionError('conflicting replicas were delivered')

    only_shared = central((Document('train-9', ('the', 'quick', 'brown')),),
                          evaluation, min_length, context)
    assert only_shared.samples == ()
    assert evaluate(only_shared.samples, weights, loss_fn, 0) == Evaluation(0, None)
    empty_eval = central(train_documents, eval_set(()), min_length, context)
    assert empty_eval.rate is None and evaluate(empty_eval.samples, weights,
                                                loss_fn, 0).count == 18
    empty_train = central((), evaluation, min_length, context)
    assert empty_train.samples == () and empty_train.rate == 0
    try:
        evaluate(reference.samples, {('train-1', 6): Fraction(-1, 2)}, loss_fn, 0)
    except ValueError:
        pass
    else:
        raise AssertionError('nonpositive weight was accepted')
    print(reference.coverage, reference.rate, expected)


def run(name):
    documents = (Document('alto', 'aababa', 'old'), Document('bass', 'babaca', 'new'),
                 Document('coda', 'aba', 'new'), Document('empty', (), 'old'))
    index = build(documents)
    if name == 'positions':
        assert valid(index) and positions(index, 'aba') == direct(index, 'aba')
        assert count(index, 'acaa') == 0 and count(index, 'aba') == 4
        print(positions(index, 'aba'), contexts(index, 'aba'))
    elif name == 'match':
        result = longest_common(index, 'zzababaz')
        assert result.tokens == tuple('ababa') and result.query_start == 2
        assert first_absent(index, 'ababaz') == tuple('ababaz')
        assert corroborate(index.documents[0], 'aaa') == (0, 1, 3)
        print(result)
    elif name == 'discriminator':
        hit = shortest_unique(index, 'alto')
        assert hit.tokens == tuple('aa') and shortest_unique(index, 'coda') is None
        print(hit, repeats(index))
    elif name == 'cohorts':
        slices = groups(index)
        sides = compare(index, 'aba', slices['old'], slices['new'])
        assert sides[0].count == 2 and sides[1].count == 2
        assert len(cover(index, ['aba', 'aa'])) == 3 and len(nonoverlap(index, 'aba')) == 3
        print(sides)
    elif name == 'structure':
        lengths = histogram(index)
        assert lengths[0] == len(frequencies(index)) and lengths[1] == len(ngrams(index, 2))
        assert lengths[-1] == 2
        print(lengths, statistics(index))
    elif name == 'versions':
        after = build(documents[1:])
        comparison = delta(index, after, 'aba')
        assert len(comparison['lost']) == 2 and len(comparison['retained']) == 2
        try:
            build(documents, max_tokens=1)
        except ValueError:
            print(comparison)
        else:
            raise AssertionError('construction limit was ignored')
    elif name == 'fm':
        compressed = build_fm((Document('a', ('x', 'y', 'x')),
                               Document('b', ('y', 'z', 'y'))), sample_rate=3)
        assert compressed.positions(({'x', 'z'}, None)) == (Position('a', 0, 2), Position('b', 1, 3))
        assert compressed.count(({'x', 'z'}, None), documents=['b']) == 1
        print(compressed.positions((None, 'y')))
    elif name == 'dedup':
        dedup()
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
