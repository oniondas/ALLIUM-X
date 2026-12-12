"""Optional extra compute: run batch jobs on one Oracle Cloud Ampere A1 (ARM) instance.

Data exchange goes through the Azure blob container set up by azure_worker.py (SAS in
.cache/azure_state.json): code (from the frozen .snap/v4), light-curve caches
(lc_inj1.tar, lc_obs.tar, see blob_upload.py) in; results_oci.tgz out every 10 minutes.
Cost guard: the instance powers itself off when the jobs finish and in any case after
`hours` hours (OCI does not bill OCPU/memory of a stopped A1 instance); `down` terminates it.
No SSH key is installed, so there is no login path.

usage:
  python scripts/oci_worker.py up "<job1>;<job2>" [ocpus] [hours]
  python scripts/oci_worker.py status | pull | down
Credentials: OCI_USER / OCI_TENANCY / OCI_FINGERPRINT / OCI_REGION / OCI_PRIVATE_KEY_B64.
"""
import base64, io, json, os, sys, tarfile
from pathlib import Path
import oci, requests

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".cache" / "oci_state.json"
AZ = json.loads((ROOT / ".cache" / "azure_state.json").read_text())
CFG = {"user": os.environ["OCI_USER"], "tenancy": os.environ["OCI_TENANCY"], "fingerprint": os.environ["OCI_FINGERPRINT"],
       "region": os.environ["OCI_REGION"], "key_content": base64.b64decode(os.environ["OCI_PRIVATE_KEY_B64"]).decode()}
T = CFG["tenancy"]
NAME = "allium-a1-worker"


def blob(name):
    return f"https://{AZ['acct']}.blob.core.windows.net/allium/{name}?{AZ['sas']}"


def code_tarball(src):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d in ("allium", "scripts"):
            tf.add(src / d, arcname=d, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        for f in ("sample_bench.csv", "dr25_stellar.csv", "inj1_lc_urls.parquet"):
            tf.add(ROOT / "data/catalogs" / f, arcname=f"data/catalogs/{f}")
    return buf.getvalue()


CLOUD_INIT = r"""#!/bin/bash
set -x
shutdown -h +__MIN__
export DEBIAN_FRONTEND=noninteractive
apt-get update -y && apt-get install -y python3-pip python3-venv curl
python3 -m venv /opt/venv && /opt/venv/bin/pip install -q numpy scipy numba astropy pandas pyarrow requests
mkdir -p /opt/allium/data/lc /opt/allium/logs && cd /opt/allium
curl -sf "__CODE__" | tar xz
curl -sf "__LCI__" | tar x -C data/lc
curl -sf "__LCO__" | tar x -C data/lc
export ALLIUM_ROOT=/opt/allium NUMBA_NUM_THREADS=1 PATH=/opt/venv/bin:$PATH
NP=$(nproc)
up() { tar czf /tmp/res.tgz -C /opt/allium results logs 2>/dev/null; curl -sf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @/tmp/res.tgz "__RES__"; }
( while true; do sleep 600; up; done ) &
IFS=';' read -ra JOBS <<< "__JOBS__"
for job in "${JOBS[@]}"; do
  set -- $job
  python3 scripts/run_batch.py $1 $2 $3 $NP >> logs/run_$1_$2.log 2>&1
done
echo ALLDONE > logs/ALLDONE
up
shutdown -h now
"""


def up(jobs, ocpus=16, hours=14):
    snap = ROOT / ".snap" / "v4"
    r = requests.put(blob("code_v4.tgz"), data=code_tarball(snap), headers={"x-ms-blob-type": "BlockBlob"}, timeout=600)
    r.raise_for_status()
    ci = (CLOUD_INIT.replace("__MIN__", str(int(hours * 60))).replace("__CODE__", blob("code_v4.tgz"))
          .replace("__LCI__", blob("lc_inj1.tar")).replace("__LCO__", blob("lc_obs.tar"))
          .replace("__RES__", blob("results_oci.tgz")).replace("__JOBS__", jobs))
    idn = oci.identity.IdentityClient(CFG)
    ad = idn.list_availability_domains(T).data[0].name
    vn = oci.core.VirtualNetworkClient(CFG)
    subnet = [s for s in vn.list_subnets(T).data if not s.prohibit_public_ip_on_vnic][0]
    c = oci.core.ComputeClient(CFG)
    img = c.list_images(T, operating_system="Canonical Ubuntu", operating_system_version="22.04",
                        shape="VM.Standard.A1.Flex", sort_by="TIMECREATED").data
    img = [i for i in img if "Minimal" not in i.display_name][0]
    d = oci.core.models.LaunchInstanceDetails(
        availability_domain=ad, compartment_id=T, display_name=NAME, shape="VM.Standard.A1.Flex",
        shape_config=oci.core.models.LaunchInstanceShapeConfigDetails(ocpus=ocpus, memory_in_gbs=max(24, 4 * ocpus)),
        source_details=oci.core.models.InstanceSourceViaImageDetails(image_id=img.id, boot_volume_size_in_gbs=60),
        create_vnic_details=oci.core.models.CreateVnicDetails(subnet_id=subnet.id, assign_public_ip=True),
        metadata={"user_data": base64.b64encode(ci.encode()).decode()})
    inst = c.launch_instance(d).data
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"id": inst.id, "jobs": jobs}))
    print("launched", inst.id[-12:], inst.lifecycle_state, "subnet", subnet.display_name, "image", img.display_name)


def status():
    s = json.loads(STATE.read_text())
    print(oci.core.ComputeClient(CFG).get_instance(s["id"]).data.lifecycle_state)


def pull():
    r = requests.get(blob("results_oci.tgz"), timeout=600)
    if r.status_code != 200:
        print("no results yet", r.status_code); return
    dest = ROOT / "results" / "oci"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tf:
        tf.extractall(dest, filter="data")
    for d in sorted((dest / "results").glob("runs_v4/*")):
        print(d.name, len(list(d.glob("*.json"))))
    print("ALLDONE" if (dest / "logs/ALLDONE").exists() else "running")


def down():
    s = json.loads(STATE.read_text())
    oci.core.ComputeClient(CFG).terminate_instance(s["id"], preserve_boot_volume=False)
    print("terminating", s["id"][-12:])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "up":
        up(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16, float(sys.argv[4]) if len(sys.argv) > 4 else 14)
    else:
        {"status": status, "pull": pull, "down": down}[cmd]()
