"""Re-run reference outputs in a temporary clean copy (standard library entry point)."""
from pathlib import Path
import tempfile, subprocess, shutil, os, sys, json
base=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as path:
    tmp=Path(path)
    for x in ("raw.json","certify.py","decimal_intervals.py","protection_sign.py"):
        shutil.copy2(base/x,tmp)
    def run(name,env=None):
        return subprocess.check_output([sys.executable,name],cwd=tmp,env=os.environ|dict(env or {})).replace(bytes([13,10]),bytes([10]))
    run("certify.py")
    cert=(tmp/"certificates.json").read_bytes().replace(bytes([13,10]),bytes([10]))
    assert len(json.loads(cert))==180 and cert==(base/"certificates.json").read_bytes().replace(bytes([13,10]),bytes([10]))
    for N in (4,30):
        check=run("protection_sign.py",{"LAST_DELAY":str(N-1)})
        expect=(base/f"protection_N{N}.json").read_bytes().replace(bytes([13,10]),bytes([10]))
        assert check==expect, (check,expect)
        out=json.loads(check)
        assert out['excluded'] and float(out['minimum_gain_bp'])>0
    print("180 baseline intervals and both signed asset-cap checks reproduce byte-for-byte.")
