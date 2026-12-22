from pathlib import Path
root=Path('.')
files={
'run_one_cycle.bat': [
 '@echo off',
 'chcp 65001 >nul',
 'cd /d "%~dp0"',
 'if not exist ".venv\\Scripts\\python.exe" (',
 '  echo First run install.bat and install_nn.bat',
 '  pause',
 '  exit /b 1',
 ')',
 'echo One-cycle test: approach, fight, return.',
 'echo Keep this window open. Click the game window to start automatically.',
 '.venv\\Scripts\\python.exe bot.py --cycles 1',
 'pause',
],
'run.bat': [
 '@echo off',
 'chcp 65001 >nul',
 'cd /d "%~dp0"',
 'if not exist ".venv\\Scripts\\python.exe" (',
 '  echo First run install.bat and install_nn.bat',
 '  pause',
 '  exit /b 1',
 ')',
 'echo Infinite farm loop. Keep this window open. Click the game window to start automatically.',
 '.venv\\Scripts\\python.exe bot.py',
 'pause',
],
}
for name,lines in files.items():
    root.joinpath(name).write_bytes(('\r\n'.join(lines)+'\r\n').encode('ascii'))
# Normalize every root .bat to CRLF; make sure it is ASCII-safe (non-ascii would be a bug now).
for p in root.glob('*.bat'):
    b=p.read_bytes().replace(b'\r\n',b'\n').replace(b'\r',b'\n').replace(b'\n',b'\r\n')
    try: b.decode('ascii')
    except UnicodeDecodeError as e: print('WARNING non-ascii in',p.name,e)
    p.write_bytes(b)
    print(p.name,'CRLF',b.count(b'\r\n'),'bytes',len(b))
