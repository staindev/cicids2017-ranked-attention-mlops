"""Download only labeled flow CSVs; no packet payloads or executable samples."""
from pathlib import Path
import argparse,urllib.request,shutil,json,time
from .common import ROOT,sha,save_json
NAMES=['Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv','Friday-WorkingHours-Morning.pcap_ISCX.csv','Monday-WorkingHours.pcap_ISCX.csv','Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv','Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv','Tuesday-WorkingHours.pcap_ISCX.csv','Wednesday-workingHours.pcap_ISCX.csv']
SIZES=[77123859,76906168,58316725,176927918,83102436,52023263,135078995,225166395]
SOURCE='https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/'
def main():
 p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');a=p.parse_args()
 out=ROOT/'data/raw';out.mkdir(parents=True,exist_ok=True); files=[]
 expected={f['file']:f['sha256'] for f in json.loads((ROOT/'data/raw_manifest.json').read_text())['files']}
 for n,s in zip(NAMES,SIZES):
    f=out/n
    if not f.exists():
      if not a.download: raise FileNotFoundError(f'Place original CSV at {f}, or use --download')
      for attempt in range(3):
       try:
        with urllib.request.urlopen(SOURCE+n,timeout=180) as r, open(f.with_suffix('.part'),'wb') as w:shutil.copyfileobj(r,w)
        f.with_suffix('.part').replace(f);break
       except Exception:
        if attempt==2:raise
        time.sleep(5*(attempt+1))
    if f.stat().st_size != s: raise ValueError(f'{n}: mirror size mismatch, verify provenance')
    digest=sha(f)
    if digest!=expected[n]:raise ValueError(f'{n}: SHA-256 differs from recorded original mirror')
    files.append({'file':n,'bytes':s,'sha256':digest})
 save_json(ROOT/'data/raw/manifest.json',{'official':'https://www.unb.ca/cic/datasets/ids-2017.html','mirror':SOURCE,'files':files,'note':'Mirror sizes and local SHA256 recorded; not publisher-signed checksums.'})
if __name__=='__main__':main()
