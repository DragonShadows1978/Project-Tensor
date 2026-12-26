"""Inject registered faults solely into the isolated M build."""
# Mutation testing (1978), unverified — lead to check. Project-Tensor ENG9-B (2026)
# anchored substitutions. CARRY-I1 selects one fault per fresh child.
import os
from pathlib import Path

from carry_i1_build import PACKED, PREFILL, sha


def inject(root):
    root = Path(root)
    if not root.is_relative_to("/tmp") or not root.parent.name.startswith("carryi1_M"):
        raise ValueError(f"unexpected mutant tree {root}")
    changes = []

    def replace(rel, ids, old, new):
        path = root / rel
        source = path.read_text()
        if source.count(old) != 1:
            raise ValueError(f"ambiguous anchor {path} {ids}")
        before = sha(path)
        path.write_text(source.replace(old, new))
        changes.append(dict(path=os.path.abspath(path), ids=ids, before_sha256=before,
                            after_sha256=sha(path), old=old, new=new))

    replace(PACKED, ["mS1"], '    carry = os.environ.get("TC_APA_SP_CARRY") or "split"',
            '''    carry = os.environ.get("TC_APA_SP_CARRY") or "split"
    if "TC_APA_SP_CARRY" not in os.environ and os.environ.get("CARRYI1_MUTANT") == "mS1":
        print("CARRYI1_MUTANT_LINE mS1", file=__import__("sys").stderr, flush=True)
        carry = "row"''')
    replace(PACKED, ["mS2"], 'def _check_dense_carry():',
            '''def _check_dense_carry():
    if os.environ.get("TC_APA_SP_CARRY") == "partition" and os.environ.get("CARRYI1_MUTANT") == "mS2":
        print("CARRYI1_MUTANT_LINE mS2", file=__import__("sys").stderr, flush=True)
        return''')
    replace(PACKED, ["mB1"], '        decode_carry = "row" if carry == "row" else "partition"',
            '''        decode_carry = "row" if carry == "row" else "partition"
        if carry == "row" and os.environ.get("CARRYI1_MUTANT") == "mB1":
            print("CARRYI1_MUTANT_LINE mB1", file=__import__("sys").stderr, flush=True)
            decode_carry = "partition"''')
    ids = ["mC1", "mC2", "mC3", "mC4"]
    replace(PREFILL, ids, "bool causal, bool partition) {", """bool causal, bool partition,
    int carry_fault) {
#ifndef CARRYI1_MUTANTS
#error M requires CARRYI1_MUTANTS
#endif""")
    replace(PREFILL, ids,
            "    if (partition && j > 0 && j % TC_APA_SPLITK_PART_KEYS == 0) bulk_max = -INFINITY;",
            """    if (partition && j > 0) {
      bool reset = j % TC_APA_SPLITK_PART_KEYS == 0;
      if (carry_fault == 1) reset = j % TC_APA_SPLITK_PART_KEYS == 1;
      if (carry_fault == 2) reset = (j - (S - L)) % TC_APA_SPLITK_PART_KEYS == 0;
      if (carry_fault == 3 && SEQ) reset = false;
      if (reset) {
        bulk_max = -INFINITY;
        if (carry_fault == 4) m = -INFINITY;
      }
    }""")
    replace(PREFILL, ids, "    spq_pf::prefill<TT,CAP,DG,SQ><<<rows,32>>>",
            r'''    int carry_fault=0;
    const char* requested=std::getenv("CARRYI1_MUTANT");
    if(partition && requested && S>TC_APA_SPLITK_PART_KEYS){
      if(std::strcmp(requested,"mC1")==0)carry_fault=1;
      if(std::strcmp(requested,"mC2")==0)carry_fault=2;
      if(std::strcmp(requested,"mC3")==0 && SQ)carry_fault=3;
      if(std::strcmp(requested,"mC4")==0)carry_fault=4;
    }
    spq_pf::prefill<TT,CAP,DG,SQ><<<rows,32>>>''')
    replace(PREFILL, ids, "codes.shape[2],scale,delta,causal,partition);",
            r'''codes.shape[2],scale,delta,causal,partition,carry_fault);
    if(carry_fault)std::fprintf(stderr,"CARRYI1_MUTANT_LINE %s\n",requested);''')
    return changes
