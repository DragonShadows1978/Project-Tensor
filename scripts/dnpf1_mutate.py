"""Inject registered faults into isolated archive overlays."""
# Mutation testing (1978), CARRY-I1 (2026) markers. Local faults per ENG-DNPF1.
# Unverified — lead to check.
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import TMP, ART, PRODUCT, archive, save, sha


def patch(text, before, after):
    if text.count(before) != 1:
        raise ValueError(before)
    return text.replace(before, after)


def inject(src):
    path = src / PRODUCT[0]
    text = path.read_text()
    begin = text.index('__device__ __forceinline__ void gated_delta_sequence')
    end = text.index('// APA_SP1_ADDITION_BEGIN', begin)
    s = text[begin:end]
    s = patch(s, 'int Dv, int L) {\n  const int j', 'int Dv, int L, int fault = 0) {\n  const int j')
    s = patch(s, 'const int hk = h / (H / Hk);', 'const int hk = fault == 4 ? h % Hk : h / (H / Hk);')
    s = patch(s, '    gated_delta_token(q + offset, k + offset, v, a, b, A_neg, dtb, out,', '''
    if (fault == 1)
      for (int r = 0; r * 32 < Dk; ++r)
        sl[r] = state_in[base + (int64_t)(lane + 32 * r) * Dv];
    if (fault == 2 && t == L - 1)
      for (int r = 0; r * 32 < Dk; ++r)
        state_out[base + (int64_t)(lane + 32 * r) * Dv] = sl[r];
    const int64_t gate = fault == 5 ? (int64_t)bb * L * H + h : token * H + h;
    gated_delta_token(q + offset, k + offset, v, a, b, A_neg, dtb, out,''')
    s = patch(s, 'sl, token * H + h, h, j,', 'sl, token * H + h, gate, h, j,')
    s = patch(s, 'h, j, Dk, Dv);\n  }', '''h, j, Dk, Dv);
    if (fault == 3)
      for (int r = 0; r * 32 < Dk; ++r)
        const_cast<float*>(state_in)[base + (int64_t)(lane + 32 * r) * Dv] = sl[r];
  }
  if (fault == 2) return;''')
    s = patch(s, 'int Dv, int L) {', 'int Dv, int L, int fault) {')
    if s.count('H, Hk, Dk, Dv, L);') != 2:
        raise ValueError("prefill signature")
    s = s.replace('H, Hk, Dk, Dv, L);','H, Hk, Dk, Dv, L, fault);')
    launch = '  launch_gated_delta(op, gated_delta_prefill_kernel'
    s = patch(s, launch, '''#ifndef DNPF1_MUTANTS
#error Missing mutant build flag
#endif
  int fault = 0;
  if (const char* id = std::getenv("DNPF1_MUTANT")) {
    for (int i = 1; i <= 5; ++i)
      if (std::string(id) == "mP" + std::to_string(i)) fault = i;
    if (!fault) throw std::runtime_error("unknown mutation");
    std::fprintf(stderr, "DNPF1_MUTANT_LINE %s\\n", id);
  }
''' + launch)
    prefix = patch(text[:begin], 'float* sl, int64_t row, int h,', 'float* sl, int64_t row, int64_t gate, int h,')
    prefix = patch(prefix, 'a[row] + dtb[h]', 'a[gate] + dtb[h]')
    prefix = patch(prefix, 'expf(-b[row])', 'expf(-b[gate])')
    path.write_text(prefix + s + text[end:])
    return ["mP" + str(i) for i in range(1,6)]


def cpu():
    src = TMP / "mQ1_key"
    rel = PRODUCT[-1]
    info = archive(src, "mQ1", [rel], [rel])
    path = src / rel
    s = patch(path.read_text(), '    cached = lru_cache(maxsize=None, typed=True)(fn)', '    cached = {}')
    path.write_text(patch(s, '            return cached(p)',
                          '            print("DNPF1_MUTANT_LINE mQ1", file=__import__("sys").stderr)\n'
                          '''            key = round(p, 3)
            if key not in cached:
                cached[key] = fn(p)
            return cached[key]'''))
    save(ART / "mQ1_SOURCE.json", dict(archive=info, sha256=sha(path)))


if __name__ == "__main__":
    cpu()
