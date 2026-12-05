from typing import Any, Callable, Optional

from typeguard import typechecked
import copy as cp

from Source.Base.archive import Archive, ArchiveEntry
from Source.Base.individual import Individual
from Source.CASH.individual import CASHIndividual


@typechecked
class CASHArchive(Archive):
    """
    Archive of evaluated CASH individuals.

    The genome is the nested pipeline configuration
    ``{node: {"name": component, "params": {...}}, ...}``. Each entry keeps the full genome (every gene,
    including the ones a pipeline does not use), but its key decides which pipelines count as the same.

    By default the key is the whole configuration serialized deterministically, so two pipelines match iff
    every node picks the same component with the same parameter values. With ``key_fn`` the key is
    ``key_fn(genotype)`` instead; the CASH EA passes its phenotype key (EA._genome_key), so pipelines that
    differ only in genes their components never pass to scikit-learn match.

    Args:
        key_fn (Optional[Callable[[Any], str]]): Maps a genotype to its archive key. None (default) keeps the
            canonical serialization of the genotype.
    """

    def __init__(self, key_fn: Optional[Callable[[Any], str]] = None) -> None:
        super().__init__()
        self._key_fn = key_fn

    def compute_key(self, individual: Individual) -> str:
        """The archive key of ``individual``: ``key_fn`` of its genotype, or its canonical serialization."""
        genotype = individual.get_genotype()
        if self._key_fn is None:
            return self._canonical_key(genotype)
        return self._key_fn(genotype)

    def build_individual(self, entry: ArchiveEntry) -> CASHIndividual:
        """Rebuild a fresh (unevaluated) CASHIndividual from a stored genome."""
        return CASHIndividual(cp.deepcopy(entry.genome))
