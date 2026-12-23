"""ENG9-C L191 name check: every script and path GPU_LINES.json's lines name exists in Build C's suite tree or worktree."""
# Prior art: none known to me (a file-existence listing).
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE = "/tmp/eng9c_tree_C"


def main():
    lines = json.load(open(os.path.join(ROOT, "artifacts/eng9c/GPU_LINES.json")))["lines"]
    in_tree = set()
    for l in lines.values():
        in_tree |= set(re.findall(r"scripts/[\w./]+\.py", l["command"] + " " + l["preflight"]))
    in_tree |= {"scripts/eng9c_suite.py", "scripts/eng9c_consumer.py", "scripts/eng9c_gpu_child.py",
                "scripts/eng9c_compare.py", "scripts/eng9c_gpu_verdict.py", "scripts/eng8h_compare.py",
                "tensor_cuda/tests/test_checkpoint.py", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py",
                "tensor_cuda/tests/test_bwd_r1_hook.py", "tensor_cuda/tests/test_eng8a_gpu.py",
                "tensor_cuda/tests/test_eng9a_autograd_state.py", "tensor_cuda/tests/test_eng9a_f1_snapshot.py",
                "tensor_cuda/tests/test_eng9a_f1_verdict_import.py", "tensor_cuda/tests/test_eng9a_verdict_import.py",
                "tensor_cuda/tests/test_eng9c_saved_revision.py", "tc_signal/tc_signal/__init__.py"}
    worktree = ["artifacts/eng9c/build/BUILD_B.json", "artifacts/eng9c/build/BUILD_C.json",
                "artifacts/eng9c/build/BUILD_TCSIG.json", "artifacts/eng9c/suite/TREE_B.json",
                "artifacts/eng9c/suite/TREE_C.json", "artifacts/eng9c/EXPECTED_CHANGES.json",
                "artifacts/eng9a_f1/suite/gpu_F/outcomes.json", "tensor_cuda/build-eng9c/B/module",
                "tensor_cuda/build-eng9c/C/module", "tensor_cuda/build-eng9c/tcsig/module"]
    consumer = ["/mnt/ForgeRealm/Project-Voice/engine/kokoro_tc/grad.py",
                "/mnt/ForgeRealm/Project-Voice/engine/kokoro_tc/model.py",
                "/mnt/ForgeRealm/Project-Voice/OnscreenReader/voices/kokoro/kokoro-v1.0.onnx",
                "/mnt/ForgeRealm/Project-Voice/OnscreenReader/voices/kokoro/voices-v1.0.bin",
                "/mnt/ForgeRealm/Project-Voice/artifacts/p1v1/build/shipped-dbe9d016c2dcc863/libkokoro_cuda.so",
                "/mnt/ForgeRealm/Project-Voice/artifacts/p1v2/build/capture-dc5735fac3fc634f/libkvtc_capture.so",
                "/mnt/ForgeRealm/Project-Voice/artifacts/hp1/lines.json",
                "/mnt/ForgeRealm/Project-Voice/artifacts/hp1/human/LJ001-0004.wav",
                "/mnt/ForgeRealm/Project-Voice/artifacts/hp1/renders/af_jessica/LJ001-0004/B/K1_post.npy",
                "/mnt/ForgeRealm/GRAPA-Native-LLM/grapa/model_mla.py", "/mnt/ForgeRealm/GRAPA-Native-LLM/grapa/loss.py"]
    out, bad = [], 0
    for p in sorted(in_tree):
        ok = os.path.exists(os.path.join(TREE, p))
        bad += not ok
        out.append(f"{'OK  ' if ok else 'MISS'} tree_C    {p}")
    for p in worktree:
        ok = os.path.exists(os.path.join(ROOT, p))
        bad += not ok
        out.append(f"{'OK  ' if ok else 'MISS'} worktree  {p}")
    for p in consumer:
        ok = os.path.exists(p)
        bad += not ok
        out.append(f"{'OK  ' if ok else 'MISS'} consumer  {p}")
    out.append(f"VERDICT {'PASS' if not bad else 'FAIL'} ({len(out)} names, {bad} missing)")
    open(os.path.join(ROOT, "artifacts/eng9c/NAME_CHECK.txt"), "w").write("\n".join(out) + "\n")
    print(out[-1])


if __name__ == "__main__":
    main()
