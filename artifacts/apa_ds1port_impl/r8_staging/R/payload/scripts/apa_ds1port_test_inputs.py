"""Prepare the external file reads of the staged pytest commands."""
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/apa_ds1port_impl'
BUILDS = ROOT / 'tensor_cuda/build-ds1port'
FORGE = Path('/mnt/ForgeRealm')
PROJECT = FORGE / 'Project-Tensor'
ARMS = ('B', 'B_hooks', 'P', 'P_hooks')
COLD = Path('/mnt/tatooine/ForgeRealm_ColdStore_20261027/NVMe')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare():
    tree = BUILDS / 'B/export'
    rows = {}

    def add(source, target, readers, expected=None, relative=False, member=None):
        source = Path(source)
        target = Path(target)
        key = str(target)
        if key in rows:
            rows[key]['readers'].extend(readers)
            return
        row = dict(source=str(source), target=key, readers=readers, expected=expected,archive_member=member,
                   relative=relative, copies={})
        rows[key] = row
        if not source.is_file():
            row['status'] = 'missing-source'
            return
        data = (subprocess.check_output(['tar','--zstd','--occurrence','-xOf',source,member],timeout=300)
                if member else None)
        row['sha256'] = hashlib.sha256(data).hexdigest() if member else sha(source)
        row['status'] = 'copied' if expected in (None, row['sha256']) else 'source-drift'
        for arm in ARMS:
            arm_dir = BUILDS / arm
            dest = arm_dir / ('export' if relative else 'test-inputs') / (
                target if relative else target.relative_to('/'))
            dest = dest.resolve()
            assert dest.is_relative_to(arm_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                if member:
                    dest.write_bytes(data)
                else:
                    shutil.copyfile(source, dest)
            assert sha(dest) == row['sha256']
            row['copies'][arm] = str(dest.relative_to(ROOT))

    ticket = 'tensor_cuda/tests/test_apa_p1_early_counter.py'
    census = json.loads((tree / 'artifacts/apa_p1_a1/INPUT_CENSUS.json').read_text())[0]
    for row in census['files'].values():
        assert row['path'].startswith('../tensor_fork_apa_wt_spq3/')
        add(ROOT / row['path'], row['path'], [ticket], row['sha256'], relative=True)

    nonpacked = PROJECT / 'tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so'
    add(nonpacked, nonpacked, ['tensor_cuda/tests/test_apa_p1f1_cpu.py'])

    prefix = 'tensor_cuda/tests/test_apa_sp'
    aliases = {}
    old_sp2 = FORGE / 'Project-Tensor-wt-apa-sp2/artifacts/apa_sp2/registration.json'
    aliases[old_sp2] = PROJECT / 'artifacts/apa_sp2/registration.json'
    for suite, fields, readers in [
        ('apa_sp3', ('external_sha256',), [prefix + '3']),
        ('apa_sp4g', ('input_sha256', 'parent_registrations'), [prefix + '4g']),
    ]:
        reg = json.loads((tree / 'artifacts' / suite / 'registration.json').read_text())
        for field in fields:
            for path, expected in reg[field].items():
                target = Path(path)
                if target.is_absolute():
                    source = aliases.get(target,target)
                    member = None
                    legacy = FORGE/'AI-AtlasForge'
                    models = FORGE/'models/gemma-4-12B-it'
                    if not source.exists() and target.is_relative_to(legacy/'workspace'):
                        source = COLD/'AI-AtlasForge_workspace.tar.zst'
                        member = str(target.relative_to(legacy))
                    if not source.exists() and target.is_relative_to(models):
                        source = COLD/'Tensor/models/gemma-4-12B-it'/target.name
                    add(source,target,readers.copy(),expected,member=member)
    for name in ('__init__.py', 'gemma4_tc.py', 'mistral7b_tc.py', 'qwen35_tc.py'):
        target = FORGE / 'GraftRepository/core' / name
        add(target, target, [prefix + '4g'])
    adapter_imports = tree / 'artifacts/apa_sp3/adapter_import_cpu.json'
    if adapter_imports.exists():
        for row in json.loads(adapter_imports.read_text())['modules'].values():
            target = Path(row['path'])
            if target.is_absolute():
                add(target, target, [prefix + '3'], row['sha256'])

    bp = FORGE / 'Project-Voice/artifacts/bp1'
    fixtures = ('adain', 'leakyrelu_0p2', 'div_constant', 'add', 'snake')
    index = bp / 'fixtures/manifest.json'
    fixture_rows = {r['file']:r['sha256'] for r in json.loads(index.read_text())['files']}
    for path, want in [
        (index, '3822b6a61978e9f510f030039aba260ecc7a264c4525eb31fb8a72bea305efee'),
        (bp / 'reference_inputs.npz', '6e9afdaf664f15e361e95d23ff179a6d469d667b689d2edd43d2802ff641c67e'),
        *((bp / 'fixtures' / f'{f}_kokoro.npz', fixture_rows[f'{f}_kokoro.npz']) for f in fixtures),
    ]:
        add(path, path, ['tensor_cuda/tests/test_bwd_r1'])

    pybind = PROJECT / 'tensor_cuda/build/_deps/pybind11-src/include/pybind11'
    readers = [f'tc_signal/tests/test_fix{n}_findings.py' for n in (2,3,6,7,8)]
    for path in sorted(pybind.rglob('*.h')):
        add(path, path, readers.copy())
    return rows


def commands(rows, arm, targets):
    files = [row for row in rows.values() if arm in row['copies'] and not row['relative']
             and any(test.startswith(reader) for test in targets for reader in row['readers'])]
    if not files:
        return []
    # Linux mount namespaces (Linux 2.4.19, 2002) and Bubblewrap (2016).
    command = ['bwrap', '--bind', '/', '/', '--dev-bind', '/dev', '/dev']
    if any(not Path(row['target']).exists() for row in files):
        command += ['--tmpfs', str(FORGE)]
        for path in (PROJECT, FORGE/'GraftRepository', FORGE/'Project-Voice'):
            command += ['--ro-bind', str(path), str(path)]
        command += ['--bind', str(ROOT), str(ROOT)]
    for row in files:
        path = ROOT / row['copies'][arm]
        assert sha(path) == row['sha256'], path
        command += ['--ro-bind', str(path), row['target']]
    return [*command, '--']


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    rows=prepare()
    with (ART/'TEST_READS_A5.json').open('w') as out:
        json.dump(rows, out, indent=2)
        out.write('\n')
