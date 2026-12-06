# APA-DS1PORT r15 round 2 handoff

**HOLD — H1 exited 1.** The r15 candidate is staged for review at manifest SHA-256 `94f51906cefa5a47124a1f8c587b358a3c50fb6ff8e3ed9ce2a20967ee5f4dcc`. H1 reached the merged P slice path and received a different CUDA error string from the registered host barrier. The governing STOP leaves r14 installed. [H1.log](H1.log) · [REPORT.md](REPORT.md)

The twelve applied hashes and fuzz-zero script patch describe the scratch candidate. The r15 seal and both provenance verifier paths passed. Lead application, L160 and GPU acceptance are pending. [APPLIED.sha256](APPLIED.sha256) · [PORT_A15.patch](PORT_A15.patch) · [G4_VERIFY.log](G4_VERIFY.log)

## Reproduce the H1 failure in the retained scratch root

```bash
scratch=/tmp/ds1port_r15b_scratch
root="$scratch/h1_root"
DS1PORT_SCRATCH_ROOT="$root" DS1PORT_ARM=P DS1PORT_OUT="$scratch/h1_out" TC_APA_SP=1 \
  PYTHONPATH="$root/tensor_cuda/build-ds1port/P_M/export/tensor_cuda:$root/tensor_cuda/build-ds1port/P:$root/scripts:$root/scripts/apa_ds1port_harness" \
  timeout 30m nice -n 19 bash "$scratch/offline" python3 -B -P scripts/apa_ds1port_h1.py
```
