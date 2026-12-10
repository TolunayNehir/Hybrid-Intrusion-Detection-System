"""Retrieve public numeric benchmark tables and verify their original checksums."""
from pathlib import Path
import hashlib
from urllib.request import urlopen

out=Path(__file__).resolve().parent/'inputs'
out.mkdir(exist_ok=True)
resources=[
 ('KDDTrain+.txt','https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt','1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95'),
 ('UNSW_NB15_training-set.csv','https://raw.githubusercontent.com/Sambhram-Gaonkar/IDNResearch/main/data/UNSW_NB15_training-set.csv','bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa')]
for filename,url,expected in resources:
    dest=out/filename
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:
        continue
    with urlopen(url,timeout=60) as response:
        body=response.read()
    if filename.endswith('.csv') and hashlib.sha256(body).hexdigest()=='0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6':
        body=body.replace(b'\n',b'\r\n')
    if hashlib.sha256(body).hexdigest()!=expected:
        raise RuntimeError(f'Input checksum mismatch for {filename}')
    dest.write_bytes(body)
