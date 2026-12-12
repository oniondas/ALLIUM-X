"""Optional extra compute: run part of the batch queue on one small Azure VM.

Design (no inbound access needed):
  * code + small catalogues are uploaded to a private blob container (SAS);
  * the VM (cloud-init) installs deps, fetches the code, downloads light curves
    directly from MAST, runs scripts/run_batch.py for the assigned jobs and
    uploads a tarball of its results to the blob every 10 minutes;
  * a DevTest auto-shutdown schedule *deallocates* the VM at a fixed time, which
    bounds the spend even if this controller disappears; `down` deletes everything.

usage:
  python scripts/azure_worker.py up "<job1>;<job2>"   e.g. "inj1 blind 100000;obs all 100000"
  python scripts/azure_worker.py status
  python scripts/azure_worker.py pull                 # fetch + unpack results tarball
  python scripts/azure_worker.py down                 # delete the resource group
Credentials: AZURE_TENANT_ID / AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_SUBSCRIPTION_ID.
"""
import base64, datetime as dt, io, json, os, subprocess, sys, tarfile, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".cache" / "azure_state.json"
SUB = os.environ["AZURE_SUBSCRIPTION_ID"]
RG, LOC, VM, SIZE = os.environ.get("ALLIUM_AZ_RG", "onion-fusion"), os.environ.get("ALLIUM_AZ_LOC", "centralindia"), "allium-worker", os.environ.get("ALLIUM_AZ_SIZE", "Standard_F4s_v2")
ARM = "https://management.azure.com"


def token():
    r = requests.post(f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}/oauth2/v2.0/token", data=dict(
        client_id=os.environ["AZURE_CLIENT_ID"], client_secret=os.environ["AZURE_CLIENT_SECRET"],
        scope=f"{ARM}/.default", grant_type="client_credentials"), timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


H = None


def arm(method, path, ver, body=None, ok=(200, 201, 202, 204)):
    r = requests.request(method, f"{ARM}/subscriptions/{SUB}{path}?api-version={ver}", json=body,
                         headers={"Authorization": f"Bearer {H}"}, timeout=120)
    if r.status_code not in ok:
        raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:800]}")
    return r.json() if r.text else {}


def wait(path, ver, field="provisioningState", target="Succeeded", tmax=900):
    t = time.time()
    while time.time() - t < tmax:
        st = arm("GET", path, ver).get("properties", {}).get(field)
        if st == target:
            return
        if st == "Failed":
            raise RuntimeError(f"{path} failed")
        time.sleep(10)
    raise TimeoutError(path)


def blob_put(acct, sas, name, data: bytes):
    r = requests.put(f"https://{acct}.blob.core.windows.net/allium/{name}?{sas}", data=data,
                     headers={"x-ms-blob-type": "BlockBlob"}, timeout=600)
    r.raise_for_status()


def code_tarball():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d in ("allium", "scripts"):
            tf.add(ROOT / d, arcname=d, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        for f in ("sample_bench.csv", "dr25_stellar.csv", "inj1_lc_urls.parquet"):
            tf.add(ROOT / "data/catalogs" / f, arcname=f"data/catalogs/{f}")
    return buf.getvalue()


CLOUD_INIT = r"""#!/bin/bash
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -y && apt-get install -y python3-pip python3-venv curl
python3 -m venv /opt/venv && /opt/venv/bin/pip install -q numpy scipy numba astropy pandas pyarrow requests
mkdir -p /opt/allium && cd /opt/allium
curl -sf "https://__ACCT__.blob.core.windows.net/allium/code.tgz?__SAS__" | tar xz
export ALLIUM_ROOT=/opt/allium NUMBA_NUM_THREADS=1 PATH=/opt/venv/bin:$PATH
NP=$(nproc)
( while true; do sleep 600; tar czf /tmp/res.tgz -C /opt/allium results logs 2>/dev/null; \
  curl -sf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @/tmp/res.tgz "https://__ACCT__.blob.core.windows.net/allium/results.tgz?__SAS__"; done ) &
mkdir -p logs
IFS=';' read -ra JOBS <<< "__JOBS__"
for job in "${JOBS[@]}"; do
  set -- $job
  kind=$1; dl=$1; [ "$kind" != "inj1" ] && dl=obs
  python3 scripts/download.py data/catalogs/sample_bench.csv $dl 16 $([ "$2" != all ] && echo $2) >> logs/download.log 2>&1
done
for job in "${JOBS[@]}"; do
  set -- $job
  python3 scripts/run_batch.py $1 $2 $3 $NP >> logs/run_$1_$2.log 2>&1
done
echo ALLDONE > logs/ALLDONE
tar czf /tmp/res.tgz -C /opt/allium results logs
curl -sf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @/tmp/res.tgz "https://__ACCT__.blob.core.windows.net/allium/results.tgz?__SAS__"
"""


def up(jobs):
    rgp = f"/resourceGroups/{RG}"
    # the resource group already exists (the credentials are scoped to it); only allium-* resources are created
    acct = "alliumx" + SUB.replace("-", "")[:12]
    sp = f"{rgp}/providers/Microsoft.Storage/storageAccounts/{acct}"
    arm("PUT", sp, "2023-01-01", {"location": LOC, "kind": "StorageV2", "sku": {"name": "Standard_LRS"},
                                  "properties": {"allowBlobPublicAccess": False, "minimumTlsVersion": "TLS1_2"}})
    wait(sp, "2023-01-01")
    arm("PUT", f"{sp}/blobServices/default/containers/allium", "2023-01-01", {"properties": {}})
    exp = (dt.datetime.utcnow() + dt.timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    st = (dt.datetime.utcnow() - dt.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    sas = arm("POST", f"{sp}/ListAccountSas", "2023-01-01", {
        "signedServices": "b", "signedResourceTypes": "co", "signedPermission": "rwcl",
        "signedProtocol": "https", "signedStart": st, "signedExpiry": exp})["accountSasToken"]
    blob_put(acct, sas, "code.tgz", code_tarball())
    net = f"{rgp}/providers/Microsoft.Network"
    arm("PUT", f"{net}/networkSecurityGroups/allium-nsg", "2023-09-01", {"location": LOC, "properties": {"securityRules": []}})
    arm("PUT", f"{net}/virtualNetworks/allium-vnet", "2023-09-01", {"location": LOC, "properties": {
        "addressSpace": {"addressPrefixes": ["10.7.0.0/16"]},
        "subnets": [{"name": "s", "properties": {"addressPrefix": "10.7.0.0/24",
                     "networkSecurityGroup": {"id": f"/subscriptions/{SUB}{net}/networkSecurityGroups/allium-nsg"}}}]}})
    wait(f"{net}/virtualNetworks/allium-vnet", "2023-09-01")
    arm("PUT", f"{net}/publicIPAddresses/allium-ip", "2023-09-01", {"location": LOC, "sku": {"name": "Standard"},
                                                                     "properties": {"publicIPAllocationMethod": "Static"}})
    wait(f"{net}/publicIPAddresses/allium-ip", "2023-09-01")
    arm("PUT", f"{net}/networkInterfaces/allium-nic", "2023-09-01", {"location": LOC, "properties": {"ipConfigurations": [{
        "name": "c", "properties": {"subnet": {"id": f"/subscriptions/{SUB}{net}/virtualNetworks/allium-vnet/subnets/s"},
                                    "publicIPAddress": {"id": f"/subscriptions/{SUB}{net}/publicIPAddresses/allium-ip"}}}]}})
    wait(f"{net}/networkInterfaces/allium-nic", "2023-09-01")
    ci = CLOUD_INIT.replace("__ACCT__", acct).replace("__SAS__", sas).replace("__JOBS__", jobs)
    pw = base64.b64encode(os.urandom(24)).decode() + "aA1!"  # never used: no inbound access
    vmp = f"{rgp}/providers/Microsoft.Compute/virtualMachines/{VM}"
    arm("PUT", vmp, "2023-09-01", {"location": LOC, "properties": {
        "hardwareProfile": {"vmSize": SIZE},
        "storageProfile": {"imageReference": {"publisher": "Canonical", "offer": "0001-com-ubuntu-server-jammy",
                                              "sku": "22_04-lts-gen2", "version": "latest"},
                           "osDisk": {"createOption": "FromImage", "diskSizeGB": 64, "deleteOption": "Delete",
                                      "managedDisk": {"storageAccountType": "Standard_LRS"}}},
        "osProfile": {"computerName": VM, "adminUsername": "allium", "adminPassword": pw,
                      "customData": base64.b64encode(ci.encode()).decode()},
        "networkProfile": {"networkInterfaces": [{"id": f"/subscriptions/{SUB}{net}/networkInterfaces/allium-nic",
                                                  "properties": {"deleteOption": "Delete"}}]}}})
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"acct": acct, "sas": sas, "jobs": jobs, "created": time.time()}))
    print("VM created")
    try:
        # cost guard: deallocate automatically at the next HH:MM UTC >= 22 h from now
        t = dt.datetime.utcnow() + dt.timedelta(hours=22)
        arm("PUT", f"{rgp}/providers/microsoft.devtestlab/schedules/shutdown-computevm-{VM}", "2018-09-15", {
            "location": LOC, "properties": {"status": "Enabled", "taskType": "ComputeVmShutdownTask",
                                            "dailyRecurrence": {"time": t.strftime("%H%M")}, "timeZoneId": "UTC",
                                            "targetResourceId": f"/subscriptions/{SUB}{vmp}"}})
        print('auto-deallocate daily at', t.strftime('%H:%M'), 'UTC')
    except Exception as e:
        print('WARNING: no auto-shutdown schedule (', str(e)[:200], ') -- run `down` yourself')


def sas():
    """Rebuild .cache/azure_state.json (blob account + fresh 4-day SAS) from the Azure credentials,
    e.g. on a new machine, so pull / kaggle_worker.py / oci_worker.py can reach the blob container."""
    acct = "alliumx" + SUB.replace("-", "")[:12]
    sp = f"/resourceGroups/{RG}/providers/Microsoft.Storage/storageAccounts/{acct}"
    st = (dt.datetime.utcnow() - dt.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    exp = (dt.datetime.utcnow() + dt.timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    tok = arm("POST", f"{sp}/ListAccountSas", "2023-01-01", {
        "signedServices": "b", "signedResourceTypes": "co", "signedPermission": "rwcl",
        "signedProtocol": "https", "signedStart": st, "signedExpiry": exp})["accountSasToken"]
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"acct": acct, "sas": tok, "jobs": "obs all 100000", "created": time.time()}))
    print("wrote", STATE, "for", acct, "valid until", exp)


def status():
    vmp = f"/resourceGroups/{RG}/providers/Microsoft.Compute/virtualMachines/{VM}"
    iv = arm("GET", f"{vmp}/instanceView", "2023-09-01")
    print([s["code"] for s in iv.get("statuses", [])])


def pull():
    s = json.loads(STATE.read_text())
    r = requests.get(f"https://{s['acct']}.blob.core.windows.net/allium/results.tgz?{s['sas']}", timeout=600)
    if r.status_code != 200:
        print("no results yet", r.status_code); return
    dest = ROOT / "results" / "azure"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tf:
        tf.extractall(dest, filter="data")
    for d in sorted((dest / "results").glob("runs_v4/*")):
        print(d.name, len(list(d.glob("*.json"))))
    print("ALLDONE" if (dest / "logs/ALLDONE").exists() else "running")


def down():
    """Delete only the resources this script created (never the resource group itself)."""
    rgp = f"/resourceGroups/{RG}"
    net = f"{rgp}/providers/Microsoft.Network"
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    steps = [(f"{rgp}/providers/microsoft.devtestlab/schedules/shutdown-computevm-{VM}", "2018-09-15"),
             (f"{rgp}/providers/Microsoft.Compute/virtualMachines/{VM}", "2023-09-01"),
             (f"{net}/networkInterfaces/allium-nic", "2023-09-01"),
             (f"{net}/publicIPAddresses/allium-ip", "2023-09-01"),
             (f"{net}/virtualNetworks/allium-vnet", "2023-09-01"),
             (f"{net}/networkSecurityGroups/allium-nsg", "2023-09-01")]
    if s.get("acct"):
        steps.append((f"{rgp}/providers/Microsoft.Storage/storageAccounts/{s['acct']}", "2023-01-01"))
    for path, ver in steps:
        for _ in range(60):  # dependent resources: retry until the VM/NIC deletions have gone through
            r = requests.delete(f"{ARM}/subscriptions/{SUB}{path}?api-version={ver}",
                                headers={"Authorization": f"Bearer {H}"}, timeout=120)
            if r.status_code in (200, 202, 204):
                if requests.get(f"{ARM}/subscriptions/{SUB}{path}?api-version={ver}",
                                headers={"Authorization": f"Bearer {H}"}, timeout=60).status_code == 404:
                    break
            elif r.status_code == 404:
                break
            time.sleep(15)
        print("deleted", path.split("/")[-1])


if __name__ == "__main__":
    H = token()
    cmd = sys.argv[1]
    {"up": lambda: up(sys.argv[2]), "status": status, "pull": pull, "down": down, "sas": sas}[cmd]()
