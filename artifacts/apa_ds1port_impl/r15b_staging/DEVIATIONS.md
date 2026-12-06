# A15 round 2 deviations

- L56 repair 1, before gate evaluation. Scratch preparation treated the absolute sealed token path as a file to copy into the scratch root. `shutil.SameFileError` identified the identical source and destination `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_apa2p/artifacts/apa_ds1/inputs/tokens_test.npy`. The retry verifies the absolute path's pinned SHA-256 directly and prepares a fresh scratch root.
