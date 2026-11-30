"""File names shared across hamilflow that deepx_dock does not export from ``deepx_dock.CONSTANT``."""

# H0, the Hamiltonian of the superposition of free-atom densities, next to hamiltonian.h5 = Delta H = H - H0.
# Same name as deepx_dock.convert.fhi_aims.aims_to_deeph.DEEPX_HAMILTONIAN0_FILENAME (written by its
# ``export_H0``), not imported from there to keep the FHI-aims converter out of the matrix-loading imports.
DEEPX_HAMILTONIAN0_FILENAME = "hamiltonian0.h5"
