"""Reject workstation paths and common credential formats in indexed project files."""
import re
import subprocess
from pathlib import Path

patterns = [rb'/home/[^\s"\x27]+', rb'/Users/[^\s"\x27]+',
            rb'sk-[A-Za-z0-9_-]{20,}', rb'ms-[A-Za-z0-9_-]{20,}',
            rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----']
failed = []
for name in subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0'):
    path = Path(name)
    if not name or not path.is_file() or name == 'scripts/check_public.py':
        continue
    if any(re.search(pattern, path.read_bytes()) for pattern in patterns):
        failed.append(name)
if failed:
    raise SystemExit('Private content detected in: ' + ', '.join(failed))
print('Public file scan passed')
