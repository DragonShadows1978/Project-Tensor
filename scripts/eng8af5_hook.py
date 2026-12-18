"""ENG8A-F5 test-only hook for nan_to_num (GM0, GM1, GM4): writes a hooked copy of an ops.cpp. Never applied to Build J.

  python3 -B -P scripts/eng8af5_hook.py <I|J> <in ops.cpp> <out ops.cpp>

Kind I: Build I's nan_to_num (grad-mode read at the mask, then from_op). Kind J: this round's nan_to_num (from_op first,
the mask when the result registered a backward), and the mM1 mutant of it. Sites, in call order:
- A: after the forward output (and, in I, after the mask read), immediately before the from_op call;
- B: immediately after from_op returns (in J before the mask decision);
- result line: just before the return, the registration and whether the mask is defined.
With ENG8AF5_HOOK unset the hook does nothing. With ENG8AF5_HOOK=<site><0|1> it prints one stderr line per site
("ENG8AF5_HOOK site=..."), and at that site sets the process-wide grad mode to 0 or 1 (tc::set_grad_enabled), as another
thread calling the C++ API there would. Every replacement is an exact text whose old text occurs once; the output path
must not exist and must lie under /tmp/eng8af5_repro/ or /tmp/eng8af5_mut/.

Prior art: fault-injection hooks at an interleaving point (deterministic schedule forcing, as in CHESS, Musuvathi et al.,
2008, here by hand at one point); no other prior art known to me.
"""
import hashlib
import json
import os
import sys

HEAD = "Tensor nan_to_num(const Tensor& a, double nan, double pinf, double ninf) {\n"
DEFS = r'''static void eng8af5_hook(char site, bool mask_defined) {
  const char* h = std::getenv("ENG8AF5_HOOK");
  if (!h) return;
  std::fprintf(stderr, "ENG8AF5_HOOK site=%c mode=%d mask_defined=%d\n", site, int(tc::grad_enabled()), int(mask_defined));
  if (h[0] == site && (h[1] == '0' || h[1] == '1')) {
    tc::set_grad_enabled(h[1] == '1');
    std::fprintf(stderr, "ENG8AF5_HOOK toggled site=%c mode=%d\n", site, int(tc::grad_enabled()));
  }
}
static void eng8af5_report(const Tensor& r, bool mask_defined) {
  if (!std::getenv("ENG8AF5_HOOK")) return;
  std::fprintf(stderr, "ENG8AF5_HOOK result registered=%d mask_defined=%d\n", int(static_cast<bool>(r.v->grad_fn)),
               int(mask_defined));
}
'''
TAIL = "g.reshape(flat), z).reshape(g.shape));\n  });\n"
PATCHES = {
    "I": [(HEAD, DEFS + HEAD),
          ('  return Tensor::from_op(out, {a}, "nan_to_num",',
           '  eng8af5_hook(\'A\', finite.defined());\n  Tensor eng8af5_r = Tensor::from_op(out, {a}, "nan_to_num",'),
          (TAIL + "}\n", TAIL + "  eng8af5_hook('B', finite.defined());\n  eng8af5_report(eng8af5_r, finite.defined());\n"
                         "  return eng8af5_r;\n}\n")],
    "J": [(HEAD, DEFS + HEAD),
          ('  Tensor r = Tensor::from_op(out, {a}, "nan_to_num",',
           '  eng8af5_hook(\'A\', finite->defined());\n  Tensor r = Tensor::from_op(out, {a}, "nan_to_num",'),
          (TAIL, TAIL + "  eng8af5_hook('B', finite->defined());\n"),
          ("  return r;\n}\nTensor reciprocal(", "  eng8af5_report(r, finite->defined());\n  return r;\n}\nTensor reciprocal(")],
}
ALLOWED = ("/tmp/eng8af5_repro/", "/tmp/eng8af5_mut/")


def apply(kind, text):
    for old, new in PATCHES[kind]:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: hook anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def main():
    kind, src, dst = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
    if not dst.startswith(ALLOWED):
        raise SystemExit(f"REFUSED: hooked sources live only under {ALLOWED}")
    if os.path.exists(dst):
        raise SystemExit(f"REFUSED: {dst} exists")
    text = open(src).read()
    out = apply(kind, text)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.write(out)
    print(json.dumps({"kind": kind, "in": src, "in_sha256": hashlib.sha256(text.encode()).hexdigest(), "out": dst,
                      "out_sha256": hashlib.sha256(out.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
