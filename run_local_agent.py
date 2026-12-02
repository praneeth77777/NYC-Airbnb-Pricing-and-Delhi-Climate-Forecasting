"""Start local inference and run both datasets in one process tree.

Download a llama.cpp binary and Qwen3-1.7B GGUF first; see docs/AGENT_SETUP.md.
"""
import argparse, os, subprocess, time
from pathlib import Path
import requests

p=argparse.ArgumentParser();p.add_argument('--server',required=True);p.add_argument('--model',required=True);p.add_argument('--port',type=int,default=41751);p.add_argument('--threads',type=int,default=3)
a=p.parse_args();root=Path(__file__).resolve().parent
logpath=root/'outputs/agent/local_server.log';logpath.parent.mkdir(parents=True,exist_ok=True)
os.environ['AGENT_BASE_URL']=f'http://127.0.0.1:{a.port}/v1';os.environ['AGENT_MODEL']='qwen3-local'
os.environ['NO_PROXY']='127.0.0.1,localhost'
with open(logpath,'w') as log:
    server=subprocess.Popen([str(Path(a.server).resolve()),'-m',str(Path(a.model).resolve()),'--host','127.0.0.1','--port',str(a.port),'-c','8192','-b','128','-ub','128','-np','1','-t',str(a.threads),'--jinja','--reasoning','off','--alias','qwen3-local'],stdout=log,stderr=log)
    try:
        client=requests.Session();client.trust_env=False
        for i in range(90):
            if server.poll() is not None:raise RuntimeError('Model server stopped; inspect local_server.log')
            try:
                if client.get(f'http://127.0.0.1:{a.port}/health',timeout=1).ok:break
            except requests.RequestException:pass
            time.sleep(1)
        else:raise TimeoutError('Model server did not become ready')
        from src.agent_workflow import run_agent
        for dataset in ['airbnb','climate']:run_agent(dataset)
    finally:
        server.terminate();server.wait(timeout=30)
