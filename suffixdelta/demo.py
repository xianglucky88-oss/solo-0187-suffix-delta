"""Show document-safe exact matching and contrast on synthetic token corpora."""
import sys
from fractions import Fraction
from . import Document, build, count, positions, build_fm
from .absent import first_absent
from .cohorts import groups
from .common import longest_common
from .complexity import histogram
from .contrast import compare
from .control import admit, prepare
from .coverage import cover
from .delta import delta
from .discriminator import shortest_unique
from .extensions import contexts
from .ngrams import ngrams
from .nonoverlap import nonoverlap
from .repeats import repeats
from .slots import Consumed, Slot, collect
from .subsequence import corroborate
from .transition_report import statistics
from .verify import direct, valid
from .vocabulary import frequencies
from .positions import Position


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
    elif name == 'control':
        # One provenance, one original length: both groups draw from the same
        # stratum, so the two sides stay comparable.
        corpus = (Document('t1', ('x', 'y', 'a', 'b'), 'en'),
                  Document('t2', ('x', 'y', 'c', 'd'), 'en'),
                  Document('t3', ('x', 'y', 'e', 'f'), 'en'),
                  Document('h1', ('x', 'y', 'g', 'h'), 'en'),
                  Document('h2', ('m', 'n', 'o', 'p'), 'en'),
                  Document('h3', ('q', 'r', 's', 't'), 'en'))
        trained = build(corpus)
        left = ('t1', 't2', 't3')
        right = ('h1', 'h2', 'h3')
        batch = prepare(trained, left, right, 2, alpha=Fraction(1, 2))
        assert batch.test.best and batch.test.best[0].tokens == ('x', 'y')
        chosen = batch.test.best[0].tokens
        slots = (Slot(('en', 4), 'head', Fraction(0), 1),)
        sent = admit(trained, batch, chosen, slots)
        assert sent.admitted
        payload = sent.plan.send()
        assert payload[0][0] == Position('t1', 2, 3) and payload[1][0] == Position('h1', 2, 3)
        report = collect(sent.plan,
                         [Consumed('head', ('en', 4), 't1', 2, Fraction(1, 4))],
                         [Consumed('head', ('en', 4), 'h1', 2, Fraction(1, 2))])
        assert report.difference == Fraction(-1, 4)
        print(batch.test.p_value, payload, report.difference)
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
