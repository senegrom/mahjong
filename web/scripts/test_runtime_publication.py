"""Offline Git regressions: publication may not alter a tree after testing."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import runtime_publication as publication

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = {path.name: path.read_text(encoding='utf-8')
             for path in sorted((ROOT / '.github/workflows').glob('*.yml'))}
REBUILD = WORKFLOWS['reduce-onnx-runtime.yml']


def job(workflow: str, name: str) -> str:
    """One job of a workflow, as it is written."""
    found = re.search(rf'^  {name}:\n(?:(?:    .*|)\n)+', workflow, re.MULTILINE)
    return found[0]


def script(text: str, step: str) -> str:
    """The commands of a named step."""
    lines = text[text.index(f'      - name: {step}\n'):].split('\n')
    begin = lines.index('        run: |') + 1
    taken = []
    for line in lines[begin:]:
        if line.strip() and not line.startswith(' ' * 10):
            break
        taken.append(line[10:])
    return '\n'.join(taken)


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.original = Path.cwd()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        os.chdir(self.repo)
        self.addCleanup(os.chdir, self.original)
        self.run_git('init', '-q')
        self.run_git('config', 'user.name', 'CI test')
        self.run_git('config', 'user.email', 'ci@example.invalid')
        for name in (*publication.RUNTIME_FILES, 'source.txt'):
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'original\n')
        self.run_git('add', '.')
        self.run_git('commit', '-qm', 'base')
        self.head = publication.git('rev-parse', 'HEAD')
        self.receipt = self.repo / 'receipt.json'

    def run_git(self, *args):
        subprocess.run(['git', *args], check=True, stdout=subprocess.DEVNULL)

    def record(self):
        Path(publication.RUNTIME_FILES[0]).write_bytes(b'\x00new runtime\xff')
        return publication.snapshot(self.receipt, self.head)


class PublicationTests(RepositoryTests):
    def test_unchanged_tree_has_no_publication(self):
        result = publication.snapshot(self.receipt, self.head)
        self.assertEqual(result['changed_paths'], [])
        self.assertEqual(publication.verify(self.receipt, self.head), result)

    def test_verified_commit_preserves_exact_tree_and_parent(self):
        result = self.record()
        publication.verify(self.receipt, self.head)
        self.run_git('commit', '-qm', 'runtime')
        self.assertEqual(publication.git('rev-parse', 'HEAD^{tree}'), result['tested_tree'])
        self.assertEqual(publication.git('rev-parse', 'HEAD^'), self.head)

    def test_rejects_unrelated_changes_before_test(self):
        Path('source.txt').write_text('unexpected')
        with self.assertRaises(RuntimeError):
            self.record()

    def test_rejects_mutation_after_test(self):
        self.record()
        Path(publication.RUNTIME_FILES[0]).write_text('not tested')
        with self.assertRaises(RuntimeError):
            publication.verify(self.receipt, self.head)

    def test_rejects_restaged_mutation_after_test(self):
        self.record()
        Path(publication.RUNTIME_FILES[0]).write_text('not tested')
        self.run_git('add', publication.RUNTIME_FILES[0])
        with self.assertRaises(RuntimeError):
            publication.verify(self.receipt, self.head)

    def test_rejects_head_movement(self):
        self.record()
        self.run_git('commit', '-qm', 'moved')
        with self.assertRaises(RuntimeError):
            publication.verify(self.receipt, self.head)

    def test_rejects_unrelated_staged_changes(self):
        self.record()
        Path('source.txt').write_text('unexpected')
        self.run_git('add', 'source.txt')
        with self.assertRaises(RuntimeError):
            publication.verify(self.receipt, self.head)


@unittest.skipUnless(shutil.which('bash'), 'needs bash')
class PushJobTests(RepositoryTests):
    """The rebuild's second job, its commands run as they are written, with a
    repository on this machine in GitHub's place."""

    def setUp(self):
        super().setUp()
        self.origin = tempfile.TemporaryDirectory()
        self.addCleanup(self.origin.cleanup)
        self.run_git('init', '-q', '--bare', self.origin.name)
        self.run_git('remote', 'add', 'origin', self.origin.name)
        # What the first job hands over, and the id of the tree it tested.
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.handed = Path(self.temp.name) / 'tested'
        self.tree = self.record()['tested_tree']
        publication.copy_to(self.handed)
        self.run_git('reset', '-q', '--hard')

    def push(self, tree=None, version='1.31.1'):
        commands = script(job(REBUILD, 'push'), 'Push the unchanged tested tree to a branch for review')
        self.summary = Path(self.temp.name) / 'summary.md'
        return subprocess.run(['bash', '-c', commands], capture_output=True, text=True, env={
            **os.environ, 'RUNNER_TEMP': Path(self.temp.name).as_posix(), 'SOURCE_SHA': self.head,
            'TESTED_TREE': tree or self.tree, 'ORT_VERSION': version, 'GITHUB_RUN_ID': '7', 'GITHUB_RUN_ATTEMPT': '2',
            'GITHUB_SERVER_URL': 'https://github.invalid', 'GITHUB_REPOSITORY': 'owner/game',
            'GITHUB_STEP_SUMMARY': self.summary.as_posix()}).returncode

    def pushed(self):
        listed = subprocess.check_output(['git', 'ls-remote', self.origin.name], text=True).split()
        return dict(zip(listed[1::2], listed[0::2]))

    def test_the_tested_files_are_pushed_to_a_branch_and_nothing_that_came_with_them(self):
        for extra in ('.github/workflows/extra.yml', 'source.txt', 'web/scripts/extra.py'):
            (self.handed / extra).parent.mkdir(parents=True, exist_ok=True)
            (self.handed / extra).write_text('not tested')
        self.assertEqual(self.push(), 0)
        branch = 'refs/heads/automation/reduced-runtime-7-2'
        self.assertEqual(list(self.pushed()), [branch])
        commit = self.pushed()[branch]
        self.assertEqual(publication.git('rev-parse', f'{commit}^{{tree}}'), self.tree)
        self.assertEqual(publication.git('rev-parse', f'{commit}^'), self.head)
        self.assertIn('compare/main...automation/reduced-runtime-7-2', self.summary.read_text(encoding='utf-8'))

    def test_a_file_that_is_not_the_tested_one_pushes_nothing(self):
        (self.handed / publication.RUNTIME_FILES[0]).write_bytes(b'something else')
        self.assertNotEqual(self.push(), 0)
        self.assertEqual(self.pushed(), {})

    def test_a_file_that_is_missing_or_a_release_that_is_none_pushes_nothing(self):
        self.assertNotEqual(self.push(version='1.31.1 `id`'), 0)
        (self.handed / publication.RUNTIME_FILES[3]).unlink()
        self.assertNotEqual(self.push(), 0)
        self.assertEqual(self.pushed(), {})


class RebuildTests(unittest.TestCase):
    """What the workflows may do, and what they install."""

    def test_one_job_alone_may_write_to_the_code_and_it_runs_nothing_but_git(self):
        may_write = [name for name, text in WORKFLOWS.items()
                     for _ in re.findall(r'contents: write|write-all', text)]
        self.assertEqual(may_write, ['reduce-onnx-runtime.yml'])
        push = job(REBUILD, 'push')
        self.assertIn('contents: write', push)
        self.assertEqual(re.findall(r'uses: ([^@\n]+)@', push), ['actions/checkout', 'actions/download-artifact'])
        self.assertEqual(push.count('run: '), 1)
        commands = script(push, 'Push the unchanged tested tree to a branch for review')
        self.assertNotRegex(commands, r'\b(python3?|pip|node|npm|npx|cargo|make|curl|wget|source|eval)\b')
        self.assertNotRegex(commands, r'\$\{\{', 'what the build job answers is read as data')

    def test_the_push_job_takes_the_files_the_snapshot_holds(self):
        named = re.search(r'files=\(\n([^)]*)\)', job(REBUILD, 'push'))[1].split()
        self.assertEqual(tuple(named), publication.RUNTIME_FILES)

    def test_every_build_tool_is_pinned_and_pip_adds_none(self):
        lines = (ROOT / 'web/runtime/requirements-build.txt').read_text(encoding='utf-8').splitlines()
        for line in lines:
            if line and not line.startswith('#'):
                self.assertRegex(line, r'^[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*$')
        installs = [line for text in WORKFLOWS.values() for line in text.splitlines()
                    if 'pip install' in line and 'requirements-build.txt' in line]
        self.assertEqual(len(installs), 2)
        for line in installs:
            self.assertIn('pip install --no-deps -r', line)


if __name__ == '__main__':
    unittest.main()
