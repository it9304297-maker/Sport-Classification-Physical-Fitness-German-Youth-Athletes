"""Download S1 Data of Lesinski et al. (2020), PLOS ONE 15(8): e0237423, into data/raw/.

Usage: python data/download_data.py
"""
import hashlib
import urllib.request
from pathlib import Path

URL = ("https://journals.plos.org/plosone/article/file?type=supplementary"
       "&id=10.1371/journal.pone.0237423.s001")
SHA256 = "14331d3396ae29ddf34703b8e05076d8159ca250ed95209228643bc4d1e1d4e8"

out = Path(__file__).resolve().parent / "raw" / "Lesinski2020_S1_Data.xlsx"
out.parent.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(URL, out)
digest = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"saved {out} ({out.stat().st_size} bytes)")
print("sha256 OK" if digest == SHA256 else f"sha256 differs: {digest}")
