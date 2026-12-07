"""Fetch only the original authors' public data file when not bundled."""
import urllib.request,zipfile,io,hashlib
from pathlib import Path
url="https://drive.google.com/uc?export=download&id=1k2cQ1hrHjYoEm_CqY5OSnyE2m4D5whUV"
target=Path(__file__).resolve().parent/'rzdatnew.csv'
digest='433ba651f862ec40c5ebee3a533dbd93e2a91011c27fa3e486b4644b9be2d8af'
if not target.exists():
    with urllib.request.urlopen(url,timeout=150) as f: data=f.read()
    with zipfile.ZipFile(io.BytesIO(data)) as f:data=f.read('Ramey_Zubairy_replication_codes/rzdatnew.csv')
    assert hashlib.sha256(data).hexdigest()==digest, 'The author input version differed from the archived version.'
    target.write_bytes(data)
assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
print('Official replication CSV hash verified.')
