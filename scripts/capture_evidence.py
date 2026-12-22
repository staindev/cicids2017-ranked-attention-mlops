"""Optional actual screenshots of local FastAPI/MLflow interfaces, using Chromium."""
import os,sys,time,subprocess,urllib.request,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from src.common import ROOT
def wait(url):
 for _ in range(45):
  try:
   with urllib.request.urlopen(url,timeout=2) as r:
    if r.status==200:return
  except Exception:time.sleep(1)
 raise RuntimeError(f'Server unavailable: {url}')
def main():
 out=ROOT/'evidence';processes=[]
 try:
  for name,cmd,url in [('mlflow',[sys.executable,'-m','mlflow','ui','--backend-store-uri','sqlite:///tracking.db','--host','127.0.0.1','--port','5000'],'http://127.0.0.1:5000'),('fastapi',[sys.executable,'-m','uvicorn','src.api:app','--host','127.0.0.1','--port','8000'],'http://127.0.0.1:8000/health')]:
   log=open(out/(name+'_server.log'),'w');p=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);processes.append((p,log));wait(url)
  with sync_playwright() as p:
   b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
   page.goto('http://127.0.0.1:5000/#/experiments/1',wait_until='networkidle',timeout=30000);page.wait_for_timeout(2500);page.screenshot(path=str(out/'mlflow_experiments.png'),full_page=True)
   page.goto('http://127.0.0.1:8000/docs',wait_until='networkidle');page.screenshot(path=str(out/'fastapi_docs.png'),full_page=True)
   # Actual server prediction request, independently of TestClient.
   meta=json.loads((ROOT/'data/processed/preprocessor.json').read_text());body=json.dumps({'features':dict(zip(meta['features'],meta['median']))}).encode();req=urllib.request.Request('http://127.0.0.1:8000/predict',data=body,headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=30) as r:(out/'http_prediction.json').write_text(r.read().decode())
   b.close()
 finally:
  for p,log in processes:
   p.terminate()
   try:p.wait(timeout=10)
   except subprocess.TimeoutExpired:p.kill()
   log.close()
if __name__=='__main__':main()
