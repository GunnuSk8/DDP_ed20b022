"""List third-party modules imported by a repo that are not importable in the current env.
Usage: python check_imports.py <repo_dir> [<repo_dir> ...]
"""
import ast
import importlib.util
import sys
from pathlib import Path

for repo in map(Path, sys.argv[1:]):
    local = {p.stem for p in repo.rglob('*.py')} | {p.name for p in repo.rglob('*') if p.is_dir()}
    mods = set()
    for f in repo.rglob('*.py'):
        try:
            tree = ast.parse(f.read_text(errors='ignore'))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods.add(node.module.split('.')[0])
    missing = sorted(m for m in mods - local - set(getattr(sys, "stdlib_module_names", ()))
                     if importlib.util.find_spec(m) is None)
    print(f'{repo.name}: missing {missing}')
