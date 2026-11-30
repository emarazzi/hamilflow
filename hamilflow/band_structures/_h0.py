"""The "probably Delta H" warning of the band-structure entry points."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def warn_if_probably_delta_h(folder: Path, h0_name: str, hamiltonian_name: str) -> None:
    """
    Warn that ``folder``'s Hamiltonian is probably Delta H = H - H0 when a real ``h0_name`` file sits next
    to it and H0 is not being added.

    A real file is written by the conversion or the projection of data converted with H0, whose
    hamiltonian.h5 is Delta H. A symlink is how ``link_ensemble_files`` (and the aligned outputs) put
    H0 next to the predictions of any model, including models trained on H: no warning then.
    """
    h0_path = Path(folder) / h0_name
    if h0_path.is_file() and not h0_path.is_symlink():
        logger.warning(f"{folder}: {h0_name} found, so {hamiltonian_name} is probably Delta H = H - H0 and its "
                       "bands are not those of H; use add_h0 (--add-h0) to add H0")
