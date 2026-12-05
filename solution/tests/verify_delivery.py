"""Verify final archives and import the isolated delivery with HF offline."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import zipfile


def main():
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from pack_solution import collect_files,FILES
    stable=root/'solution-stable-1.7018.zip'; optimized=root/'solution-optimized.zip'
    expected='0e27591a595c1623bd052901968f23dd80478e5899e9523cfa36b07571f8aea6'
    assert hashlib.sha256(stable.read_bytes()).hexdigest()==expected
    assert subprocess.check_output(['git','show','passed-1.7018:solution-stable-1.7018.zip'],cwd=root)==stable.read_bytes()
    assert optimized.read_bytes()==(root/'solution.zip').read_bytes()
    payloads=collect_files()
    with zipfile.ZipFile(optimized) as archive:
        assert archive.testzip() is None
        assert archive.namelist()==list(payloads)
        for info in archive.infolist():
            assert stat.S_ISREG(info.external_attr>>16)
            assert archive.read(info.filename)==payloads[info.filename]
        run=archive.getinfo('solution/run.sh')
        assert run.external_attr>>16 & 0o777==0o755
        assert b'\r' not in archive.read(run.filename)
        with tempfile.TemporaryDirectory(prefix='soup-package-check-') as temp:
            archive.extractall(temp)
            modules=['solution.'+Path(name).stem for name in FILES if name.endswith('.py') and name!='__init__.py']
            code='import importlib,pathlib,solution; assert pathlib.Path(solution.__file__).parent==pathlib.Path.cwd()/"solution"; '
            code+='; '.join('importlib.import_module('+repr(name)+')' for name in modules)
            env={**os.environ,'PYTHONPATH':temp,'HF_HUB_OFFLINE':'1',
                 'TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
            subprocess.run([sys.executable,'-B','-c',code],cwd=temp,env=env,check=True)
    report=dict(pass_=True,optimized_bytes=optimized.stat().st_size,
        optimized_sha256=hashlib.sha256(optimized.read_bytes()).hexdigest(),
        stable_bytes=stable.stat().st_size,stable_sha256=expected,files=list(payloads),
        import_smoke='all packaged modules from isolated extracted ZIP, HF offline',
        lf=True,crc=True,identical_default_zip=True)
    report['pass']=report.pop('pass_')
    (root/'quick/competitive-package.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
