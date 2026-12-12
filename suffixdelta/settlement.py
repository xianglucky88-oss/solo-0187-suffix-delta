"""Fixed-model batch loss settlement over the samples actually consumed."""
import hashlib
from .dispatch import IncompleteBatch, ReportConflict, Sample, StationReport


class ReferenceModel:
    """Deterministic stand-in for the single fixed model shared by every station.

    The same model identifier yields identical per-sample losses at every
    station, so weighted batch losses are reproducible from sample identities.
    """

    def __init__(self, model_id='fixed-reference'):
        if not isinstance(model_id, str) or not model_id:
            raise ValueError('model_id must be a nonempty string')
        self.model_id = model_id

    def loss(self, sample):
        if not isinstance(sample, Sample):
            raise ValueError('expected a Sample')
        digest = hashlib.sha256(f'{self.model_id}|{sample.document}|{sample.target_position}'.encode())
        value = int.from_bytes(digest.digest()[:8], 'big') / 2 ** 64
        return value


class Batch:
    """The samples a station was told to consume in one dispatch round."""

    def __init__(self, samples):
        identities = [sample.identity for sample in samples]
        if len(identities) != len(set(identities)):
            raise ValueError('a batch cannot repeat a sample identity')
        self.samples = tuple(samples)
        self._weights = {sample.identity: sample.weight for sample in self.samples}
        self._reports = {}

    def report(self, station_report):
        if not isinstance(station_report, StationReport):
            raise ValueError('expected a StationReport')
        unknown = [identity for identity in station_report.sample_ids if identity not in self._weights]
        if unknown:
            raise ReportConflict(f'station consumed undispatched samples: {unknown[:3]}')
        previous = self._reports.get(station_report.station)
        if previous is not None:
            if previous != station_report:
                raise ReportConflict(f'conflicting report from station {station_report.station}')
            return
        seen = {}
        for other in self._reports.values():
            for identity in other.sample_ids:
                seen[identity] = other.station
        for identity in station_report.sample_ids:
            if identity in seen:
                raise ReportConflict(
                    f'sample {identity} reported by both {seen[identity]} and {station_report.station}')
        self._reports[station_report.station] = station_report

    def pending_stations(self, stations):
        reported = set(self._reports)
        return tuple(name for name in stations if name not in reported)

    def is_settleable(self, stations):
        return not self.pending_stations(stations)

    def settle(self, stations, model):
        missing = self.pending_stations(stations)
        if missing:
            raise IncompleteBatch(f'awaiting reports from: {missing}')
        if not self.samples:
            return None
        reports = tuple(self._reports[name] for name in stations)
        weight_total = sum(report.weight_sum for report in reports)
        if weight_total <= 0:
            raise ReportConflict('a nonempty batch cannot have zero total weight')
        consumed = {identity for report in reports for identity in report.sample_ids}
        dispatched = set(self._weights)
        if consumed != dispatched:
            raise ReportConflict('consumed sample set does not match the dispatched batch')
        loss_total = sum(report.loss_sum for report in reports)
        return loss_total / weight_total


def station_report(station, batch, model):
    """Compute one station's report locally using the shared fixed model."""
    sample_ids, loss_sum, weight_sum = [], 0.0, 0.0
    for sample in batch.samples:
        sample_ids.append(sample.identity)
        loss_sum += model.loss(sample) * sample.weight
        weight_sum += sample.weight
    return StationReport(station, tuple(sample_ids), loss_sum, weight_sum, len(batch.samples))
