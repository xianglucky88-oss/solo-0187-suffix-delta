"""Sites reassemble and scrub their own windows; full originals stay on-site."""
from dataclasses import dataclass
from .cleaned import check_context, check_minimum, clean, sample_positions
from .eval_coverage import covered_positions
from .evalset import EvalSet
from .originals import reassemble
from .windows import Window


@dataclass(frozen=True)
class Site:
    """A named batch of windows belonging to one site."""
    name: str
    windows: tuple

    def __post_init__(self):
        windows = tuple(self.windows)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('site name must be nonempty')
        if any(not isinstance(window, Window) for window in windows):
            raise ValueError('site windows must be Window instances')
        object.__setattr__(self, 'windows', windows)


@dataclass(frozen=True)
class SiteResult:
    """Derived artifacts that may leave a site; raw originals never do."""
    site: str
    cleaned: tuple
    samples: tuple
    coverage: tuple


def process_site(site, evalset, min_length, context):
    """Reassemble the site's originals, deduct shared runs and derive samples
    plus the site's contribution to evaluation coverage, all on-site."""
    if not isinstance(site, Site):
        raise ValueError('expected a Site')
    if not isinstance(evalset, EvalSet):
        raise ValueError('expected an EvalSet')
    check_minimum(min_length)
    check_context(context)
    originals = reassemble(site.windows)
    cleaned = tuple(clean(original, evalset.index, min_length) for original in originals)
    samples = tuple(sample for entry in cleaned
                    for sample in sample_positions(entry, context))
    coverage = covered_positions(originals, evalset.documents, min_length)
    return SiteResult(site.name, cleaned, samples, coverage)
