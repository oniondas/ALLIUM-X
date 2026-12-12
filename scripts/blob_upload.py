"""Upload a (large) file to the Azure blob container used by azure_worker.py, in parallel blocks.
usage: python scripts/blob_upload.py <file> <blob_name>"""
import base64, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / ".cache/azure_state.json").read_text())
url = f"https://{s['acct']}.blob.core.windows.net/allium/{sys.argv[2]}"
H = {"x-ms-version": "2021-08-06"}
BS = 64 * 2**20
path = sys.argv[1]
size = Path(path).stat().st_size
ids = [base64.b64encode(f"{i:08d}".encode()).decode() for i in range((size + BS - 1) // BS)]

def put(i):
    with open(path, "rb") as f:
        f.seek(i * BS); data = f.read(BS)
    for _ in range(5):
        r = requests.put(f"{url}?comp=block&blockid={requests.utils.quote(ids[i])}&{s['sas']}", data=data, headers=H, timeout=600)
        if r.status_code == 201:
            return
    r.raise_for_status()

with ThreadPoolExecutor(6) as ex:
    list(ex.map(put, range(len(ids))))
xml = "<?xml version='1.0' encoding='utf-8'?><BlockList>" + "".join(f"<Latest>{b}</Latest>" for b in ids) + "</BlockList>"
r = requests.put(f"{url}?comp=blocklist&{s['sas']}", data=xml, headers=H, timeout=600)
r.raise_for_status(); print("uploaded", sys.argv[2], size / 2**20, "MiB")
