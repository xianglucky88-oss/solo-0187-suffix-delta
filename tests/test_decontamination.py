"""Tests for station-windowed decontamination and batch settlement."""
import unittest

from suffixdelta import (Batch, Coverage, Document, IncompleteBatch, ReferenceModel,
                         ReportConflict, Reconciler, Sample, Station,
                         StationReport, Window, WindowReport,
                         guarantees_coverage, window_document)
from suffixdelta.crossmatch import cross_window_coverage, window_coverage
from suffixdelta.pipeline import (full_document_coverage, retained_samples,
                                  windowed_coverage)
from suffixdelta.retained import make_samples, retained_fragments
from suffixdelta.settlement import station_report
from suffixdelta.builder import build
from suffixdelta.windowing import window_documents


def brute_force_coverage(eval_docs, train_tokens, min_length):
    """Position-based reference: a token is covered if it sits in a shared
    substring of length >= min_length."""
    vocab_index = build(tuple(eval_docs))
    covered = [False] * len(train_tokens)
    for width in range(min_length, len(train_tokens) + 1):
        for start in range(len(train_tokens) - width + 1):
            piece = tuple(train_tokens[start:start + width])
            if any(doc.tokens == piece or any(
                    doc.tokens[i:i + width] == piece
                    for i in range(len(doc.tokens) - width + 1))
                   for doc in eval_docs):
                for i in range(start, start + width):
                    covered[i] = True
    intervals, low = [], None
    for i, flag in enumerate(covered + [False]):
        if flag and low is None:
            low = i
        elif not flag and low is not None:
            intervals.append((low, i))
            low = None
    return tuple(intervals)


class WindowingTests(unittest.TestCase):
    def test_windows_tile_the_whole_document_with_original_offsets(self):
        doc = Document('d', tuple('abcdefgh'))
        pieces = window_document(doc, 5, 2)
        self.assertEqual([(p.origin, p.stop, p.tokens) for p in pieces], [
            (0, 5, tuple('abcde')), (3, 8, tuple('defgh'))])
        # union of windows covers every original position exactly in content
        for position in range(8):
            owners = [p for p in pieces if p.origin <= position < p.stop]
            self.assertTrue(owners)
            self.assertTrue(all(p.tokens[position - p.origin] == doc.tokens[position] for p in owners))

    def test_short_final_window_is_flushed(self):
        doc = Document('d', tuple('abcdefg'))
        pieces = window_document(doc, 4, 1)
        self.assertEqual([(p.origin, p.stop) for p in pieces], [(0, 4), (3, 7)])

    def test_empty_document_has_no_windows(self):
        self.assertEqual(window_document(Document('empty', ()), 4, 2), ())

    def test_coverage_guard(self):
        self.assertTrue(guarantees_coverage(5, 3, 4))
        self.assertFalse(guarantees_coverage(5, 2, 4))   # overlap too small
        self.assertFalse(guarantees_coverage(3, 2, 4))   # window shorter than min
        with self.assertRaises(ValueError):
            guarantees_coverage(3, 3, 2)
        with self.assertRaises(ValueError):
            window_documents([Document('d', 'ab')], 0, 0)

    def test_window_rejects_content_mismatch(self):
        station = Station('s', [Document('d', tuple('abcdef'))])
        with self.assertRaises(Exception):
            station.send(Window('d', 0, tuple('xyz')))
        with self.assertRaises(Exception):
            station.send(Window('d', 4, tuple('efgh')))


class CrossWindowMatchingTests(unittest.TestCase):
    def test_cut_straddling_fragment_is_recovered_and_deduplicated(self):
        eval_docs = [Document('e', tuple('xxabcdefyy'))]
        train = Document('t', tuple('zzabcdefzz'))   # shared abcdef at 2..8
        # windows of 5 cut straight through the shared fragment
        eval_station = Station('eval', eval_docs)
        train_station = Station('train', [train])
        eval_rec, eval_keys = Reconciler(), []
        for piece in window_document(eval_docs[0], 5, 3):
            eval_rec.accept(eval_station.send(piece))
            eval_keys.append(piece.key)
        train_rec, train_keys = Reconciler(), []
        for piece in window_document(train, 5, 3):
            train_rec.accept(train_station.send(piece))
            train_keys.append(piece.key)
        self.assertTrue(guarantees_coverage(5, 3, 4))
        eval_index = build(eval_rec.evaluation_documents(eval_keys))
        per_window = cross_window_coverage(eval_index, train_rec.reports(), 4)
        coverages = train_rec.coverage(per_window, train_keys)
        self.assertEqual(len(coverages), 1)
        self.assertEqual(coverages[0].intervals, ((2, 8),))
        self.assertEqual(coverages[0].covered_tokens(), 6)
        self.assertEqual(coverages[0].intervals,
                         brute_force_coverage(eval_docs, train.tokens, 4))

    def test_window_matches_never_bridge_documents(self):
        eval_docs = [Document('e1', ('a', 'b')), Document('e2', ('c', 'd'))]
        train = Document('t', ('a', 'b', 'c', 'd'))
        eval_station = Station('eval', eval_docs)
        train_station = Station('train', [train])
        eval_rec, eval_keys = Reconciler(), []
        for doc in eval_docs:
            for piece in window_document(doc, 2, 0):
                eval_rec.accept(eval_station.send(piece))
                eval_keys.append(piece.key)
        pieces = window_document(train, 4, 0)
        eval_index = build(eval_rec.evaluation_documents(eval_keys))
        intervals = window_coverage(eval_index, pieces[0], 2)
        # 'ab' and 'cd' each exist in one evaluation document, but the bridge
        # token 'bc' does not: matches stay disjoint instead of one (0, 4) run
        self.assertEqual(intervals, ((0, 2), (2, 4)))
        covered = {i for low, high in intervals for i in range(low, high)}
        expected = {i for low, high in brute_force_coverage(eval_docs, train.tokens, 2)
                    for i in range(low, high)}
        self.assertEqual(covered, expected)


class ReconciliationTests(unittest.TestCase):
    def _report(self, **overrides):
        fields = dict(station='s', document='d', origin=0,
                      tokens=tuple('abc'), length=6)
        fields.update(overrides)
        return WindowReport(**fields)

    def test_duplicate_report_counts_once(self):
        reconciler = Reconciler()
        reconciler.accept(self._report())
        reconciler.accept(self._report(station='other'))
        self.assertEqual(reconciler.documents(), ('d',))
        self.assertEqual(len(reconciler.reports()), 1)

    def test_content_conflict_is_rejected(self):
        reconciler = Reconciler()
        reconciler.accept(self._report())
        with self.assertRaises(ReportConflict):
            reconciler.accept(self._report(tokens=tuple('abd')))

    def test_length_conflict_is_rejected(self):
        reconciler = Reconciler()
        reconciler.accept(self._report())
        with self.assertRaises(ReportConflict):
            reconciler.accept(self._report(origin=3, length=7))

    def test_missing_windows_block_delivery(self):
        reconciler = Reconciler()
        reconciler.accept(self._report())
        expected = [('d', 0), ('d', 3)]
        self.assertEqual(reconciler.missing_windows(expected), (('d', 3),))
        with self.assertRaises(IncompleteBatch):
            reconciler.evaluation_documents(expected)
        with self.assertRaises(IncompleteBatch):
            reconciler.coverage({('d', 0): ()}, expected)
        reconciler.accept(self._report(origin=3, tokens=tuple('def')))
        self.assertTrue(reconciler.is_complete(expected))


class RetainedSamplesTests(unittest.TestCase):
    def test_gaps_split_fragments_and_samples_keep_identity(self):
        doc = Document('d', tuple('abcdefghij'))
        coverage = Coverage('d', ((2, 4), (7, 9)))   # remove cd and hi
        fragments = retained_fragments(doc.tokens, coverage.intervals)
        self.assertEqual(fragments, ((0, 2), (4, 7), (9, 10)))
        samples = make_samples(doc, coverage)
        identities = [(s.document, s.target_position) for s in samples]
        # fragment of one token yields no next-token sample; targets stay in place
        self.assertEqual(identities, [
            ('d', 1), ('d', 5), ('d', 6)])
        first = samples[0]
        self.assertEqual((first.context, first.target), (('a',), 'b'))
        # the second fragment restarts its context independently at position 4
        self.assertEqual((samples[1].context, samples[1].target), (('e',), 'f'))
        self.assertEqual((samples[2].context, samples[2].target), (('e', 'f'), 'g'))

    def test_fully_covered_document_yields_no_samples(self):
        doc = Document('d', tuple('abc'))
        samples = make_samples(doc, Coverage('d', ((0, 3),)))
        self.assertEqual(samples, ())


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.model = ReferenceModel('m')
        self.samples = tuple(
            Sample('d', i, tuple('x' * i), 'y', 1.0) for i in range(1, 5))

    def test_empty_batch_settles_to_none(self):
        batch = Batch(())
        self.assertEqual(batch.pending_stations(('s',)), ('s',))
        batch.report(station_report('s', batch, self.model))
        self.assertTrue(batch.is_settleable(('s',)))
        self.assertIsNone(batch.settle(('s',), self.model))

    def test_awaiting_report_blocks_settlement(self):
        batch = Batch(self.samples)
        batch.report(station_report('s1', batch, self.model))
        with self.assertRaises(IncompleteBatch):
            batch.settle(('s1', 's2'), self.model)

    def test_duplicate_report_once_conflicting_report_rejected(self):
        batch = Batch(self.samples)
        report = station_report('s1', batch, self.model)
        batch.report(report)
        batch.report(report)  # identical re-report is ignored
        tampered = StationReport('s1', report.sample_ids, report.loss_sum + 1.0,
                                 report.weight_sum, report.count)
        with self.assertRaises(ReportConflict):
            batch.report(tampered)

    def test_sample_reported_by_two_stations_is_rejected(self):
        left = Batch(self.samples)
        r1 = StationReport('s1', (self.samples[0].identity,), 0.5, 1.0, 1)
        r2 = StationReport('s2', (self.samples[0].identity,), 0.5, 1.0, 1)
        left.report(r1)
        with self.assertRaises(ReportConflict):
            left.report(r2)

    def test_weighted_loss_matches_consumed_samples(self):
        batch = Batch(self.samples)
        expected = sum(self.model.loss(s) * s.weight for s in self.samples) / \
            sum(s.weight for s in self.samples)
        batch.report(station_report('s1', batch, self.model))
        self.assertAlmostEqual(batch.settle(('s1',), self.model), expected)

    def test_undispatched_sample_is_rejected(self):
        batch = Batch(self.samples[:2])
        foreign = Sample('other', 9, ('x',), 'y')
        report = StationReport('s1', (foreign.identity,), 1.0, 1.0, 1)
        with self.assertRaises(ReportConflict):
            batch.report(report)

    def test_min_length_fragment_exactly_on_a_cut_is_captured(self):
        eval_docs = [Document('e', tuple('000abcd000'))]
        train = Document('t', tuple('11abcd22'))
        # window=4, overlap=3 is the smallest scheme that guarantees min_length=4
        self.assertTrue(guarantees_coverage(4, 3, 4))
        coverages, *_ = windowed_coverage(
            [Station('ev', eval_docs)], [Station('tr', [train])], 4, 3, 4)
        self.assertEqual(coverages[0].intervals, ((2, 6),))
        # an under-guaranteed scheme is refused rather than silently missing it
        with self.assertRaises(ValueError):
            windowed_coverage(
                [Station('ev', eval_docs)], [Station('tr', [train])], 4, 2, 4)


class InvarianceTests(unittest.TestCase):
    def setUp(self):
        # shared fragments deliberately straddle every tested cut
        self.eval_docs = [
            Document('eval-1', tuple('zzabcdefghqq')),       # abcdefgh
            Document('eval-2', tuple('012mnopqrs34')),       # mnopqrs
        ]
        self.train_docs = [
            Document('tr-a', tuple('kkabcdefghkkmnopqrszz')),
            Document('tr-b', tuple('abcdefgh' + 'tttt' + 'mnopqrs')),
            Document('tr-c', tuple('xyz')),
        ]
        self.min_length = 4

    def _run(self, stations, window, overlap):
        eval_stations = [Station('eval', self.eval_docs)]
        coverages, _er, _tr, _keys = windowed_coverage(
            eval_stations, stations, window, overlap, self.min_length)
        samples_by_station = retained_samples(stations, coverages)
        return {c.document: c.intervals for c in coverages}, samples_by_station

    def _token_sets(self, interval_map):
        return {doc: frozenset(i for low, high in intervals for i in range(low, high))
                for doc, intervals in interval_map.items()}

    def test_windowed_coverage_equals_full_document_reference(self):
        reference = {
            doc.key: brute_force_coverage(self.eval_docs, doc.tokens, self.min_length)
            for doc in self.train_docs}
        for window, overlap in ((8, 3), (5, 3), (11, 7), (20, 10)):
            stations = [Station('only', self.train_docs)]
            coverage, _ = self._run(stations, window, overlap)
            self.assertEqual(self._token_sets(coverage), self._token_sets(reference),
                             f'window={window} overlap={overlap}')
            # also equals the full-document streaming reference
            self.assertEqual(
                self._token_sets(full_document_coverage(
                    self.eval_docs, self.train_docs, self.min_length)),
                self._token_sets(reference))

    def test_samples_and_settlement_invariant_across_partitions(self):
        model = ReferenceModel('fixed')
        baseline_stations = [Station('only', self.train_docs)]
        base_coverage, base_samples = self._run(baseline_stations, 8, 3)
        baseline_batch = Batch(tuple(s for group in base_samples.values() for s in group))
        baseline_batch.report(station_report('only', baseline_batch, model))
        baseline_loss = baseline_batch.settle(('only',), model)

        # repartition: two stations, different windowing, different overlaps
        stations = [
            Station('north', self.train_docs[:2]),
            Station('south', self.train_docs[2:]),
        ]
        coverage, samples = self._run(stations, 5, 3)
        self.assertEqual(coverage, base_coverage)
        all_samples = tuple(s for group in samples.values() for s in group)
        base_all = tuple(s for group in base_samples.values() for s in group)
        self.assertEqual(sorted(s.identity for s in all_samples),
                         sorted(s.identity for s in base_all))
        self.assertEqual({s.identity: (s.context, s.target) for s in all_samples},
                         {s.identity: (s.context, s.target) for s in base_all})

        # one batch with per-station reports settles to the identical loss
        batch = Batch(all_samples)
        names = []
        for station in stations:
            local = type('LocalBatch', (), {'samples': samples[station.name]})()
            batch.report(station_report(station.name, local, model))
            names.append(station.name)
        self.assertAlmostEqual(batch.settle(tuple(names), model), baseline_loss)

    def test_eval_originals_are_not_required_for_training_matches(self):
        # neither side receives the other's originals; only windows cross
        eval_stations = [Station('eval', self.eval_docs)]
        stations = [Station('only', self.train_docs)]
        coverages, _er, _tr, _keys = windowed_coverage(
            eval_stations, stations, 6, 3, self.min_length)
        coverage = {c.document: c.intervals for c in coverages}
        reference = {
            doc.key: brute_force_coverage(self.eval_docs, doc.tokens, self.min_length)
            for doc in self.train_docs}
        self.assertEqual(self._token_sets(coverage), self._token_sets(reference))

    def test_windowing_schemes_on_two_sides_stay_equivalent(self):
        reference = {
            doc.key: brute_force_coverage(self.eval_docs, doc.tokens, self.min_length)
            for doc in self.train_docs}
        for eval_shape, train_shape in (((8, 3), (8, 3)), ((5, 3), (11, 7)),
                                        ((13, 9), (6, 3))):
            eval_stations = [Station('eval', self.eval_docs)]
            stations = [Station('only', self.train_docs)]
            coverages, *_ = windowed_coverage(
                eval_stations, stations, *train_shape, self.min_length)
            # rebuild with eval-side windowing variation too
            ev_w, ev_o = eval_shape
            tr_w, tr_o = train_shape
            if not guarantees_coverage(ev_w, ev_o, self.min_length):
                continue
            er, ee = Reconciler(), []
            for station in eval_stations:
                for document in station.documents:
                    for piece in window_document(document, ev_w, ev_o):
                        er.accept(station.send(piece))
                        ee.append(piece.key)
            tr, te = Reconciler(), []
            for station in stations:
                for document in station.documents:
                    for piece in window_document(document, tr_w, tr_o):
                        tr.accept(station.send(piece))
                        te.append(piece.key)
            from suffixdelta.builder import build as _build
            from suffixdelta.crossmatch import cross_window_coverage as _cw
            index = _build(er.evaluation_documents(ee))
            per_window = _cw(index, tr.reports(), self.min_length)
            coverages = tr.coverage(per_window, te)
            self.assertEqual(
                self._token_sets({c.document: c.intervals for c in coverages}),
                self._token_sets(reference), f'{eval_shape}/{train_shape}')


if __name__ == '__main__':
    unittest.main()
