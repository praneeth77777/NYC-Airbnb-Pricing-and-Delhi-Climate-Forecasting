"""Use the lecture's AI Data Science Team EDA agent with real LLM tool calls.

Supports a local OpenAI-compatible model server or a configured provider.
No API key is hardcoded or written to the evidence files.
"""
from pathlib import Path
import os, json, time, base64, shutil, hashlib
import pandas as pd
from langchain_openai import ChatOpenAI
from openai import DefaultHttpxClient, DefaultAsyncHttpxClient
from langchain_core.messages import HumanMessage
from ai_data_science_team.ds_agents import EDAToolsAgent

ROOT=Path(__file__).resolve().parents[1]

def run_agent(dataset, llm=None):
    out=ROOT/'outputs'/'agent'/dataset;out.mkdir(parents=True,exist_ok=True)
    if dataset=='airbnb':
        # Same training partition as Part 1, with direct person identifiers removed.
        raw=pd.read_csv(ROOT/'data/raw/AB_NYC_2019.csv')
        manifest=pd.read_csv(ROOT/'outputs/airbnb/split_manifest.csv')
        rows=manifest.loc[manifest.partition=='train','source_row']
        data=raw.loc[rows].drop(columns=['host_id','host_name','name','id'])
    elif dataset=='climate':
        raw=pd.read_csv(ROOT/'data/raw/DailyDelhiClimateTrain.csv')
        data=raw.loc[raw.date<'2016-01-01'].copy()
    else:raise ValueError(dataset)
    if llm is None:
        llm=ChatOpenAI(model=os.environ.get('AGENT_MODEL','qwen3-local'),
            base_url=os.environ.get('AGENT_BASE_URL','http://127.0.0.1:41751/v1'),
            api_key=os.environ.get('OPENAI_API_KEY','local-only'),temperature=0,
            http_client=DefaultHttpxClient(trust_env=False),
            http_async_client=DefaultAsyncHttpxClient(trust_env=False),
            max_tokens=900,timeout=240,max_retries=1)
    prompts=[
      'Analyze the supplied training dataset. First use explain_data with n_sample=2 and skip_stats=False. Then use describe_dataset. Do not use any other tools in this request. After those two tools return, write at most 160 words covering schema, missingness, skew, and any suspicious measurements. Do not guess numbers. Do not call a tool twice. Return a final answer after using both tools. /no_think',
      'Use visualize_missing exactly once, with n_sample=500. No other tools. Then briefly explain which columns have missing values and what the visualization can and cannot prove. Do not repeat the tool. /no_think',
      'Create an automated EDA report by calling generate_sweetviz_report exactly once. The real columns are '+', '.join(data.columns)+'. Use target="'+('price' if dataset=='airbnb' else 'meantemp')+'", report_name="agent_eda.html", open_browser=False, include_html=False. Do not invent a target column. No other tools. Then summarize what the report contains in at most 100 words. /no_think'
    ]
    records=[]
    for step,prompt in enumerate(prompts,1):
        existing=out/f'step_{step}_trace.json'
        if existing.exists():
            record=json.loads(existing.read_text())
            records.append({k:v for k,v in record.items() if k!='messages'})
            print(dataset,'REUSING COMPLETED EVIDENCE STEP',step,flush=True)
            continue
        print(dataset,'AGENT STEP',step,flush=True)
        agent=EDAToolsAgent(model=llm,invoke_react_agent_kwargs={'recursion_limit':12})
        started=time.time()
        agent.invoke_agent(user_instructions=prompt,data_raw=data,messages=[HumanMessage(content=prompt)])
        # Preserve the original graph state. The package's get_response deduplicator
        # assumes all messages are objects; explicit HumanMessage avoids its tuple bug.
        response=agent.response
        # Preserve actual messages and tool artifacts; no reconstructed or mock trace.
        serial=[]
        for m in response.get('messages',[]):
            serial.append(m.model_dump(mode='json') if hasattr(m,'model_dump') else m)
        record={'dataset':dataset,'step':step,'user_prompt':prompt,'rows':len(data),'columns':list(data),
                'seconds':round(time.time()-started,2),'tool_calls':agent.get_tool_calls(),
                'messages':serial,'final_answer':agent.get_ai_message()}
        (out/f'step_{step}_trace.json').write_text(json.dumps(record,indent=2,default=str))
        (out/f'step_{step}_answer.md').write_text(str(record['final_answer']))
        for mi,m in enumerate(serial):
            art=m.get('artifact') or {}
            if isinstance(art,dict):
                for k,v in art.items():
                    if isinstance(v,str) and k.endswith('_plot'):
                        try:(out/f'step_{step}_{k}.png').write_bytes(base64.b64decode(v))
                        except (ValueError,TypeError):pass
                    if isinstance(v,str) and ('path' in k or 'file' in k) and Path(v).is_file() and Path(v).suffix=='.html':
                        shutil.copy2(v,out/f'step_{step}_sweetviz.html')
                    if k=='describe_df':pd.DataFrame(v).to_csv(out/f'step_{step}_describe.csv',index=False)
        records.append({k:v for k,v in record.items() if k!='messages'})
        print('TOOL CALLS',record['tool_calls'],flush=True)
    meta={'tool':'AI Data Science Team EDAToolsAgent','package_version':'0.0.0.9017',
          'llm':os.environ.get('AGENT_MODEL','qwen3-local'),'model_family':'Qwen3-1.7B Q4_K_M (local)',
          'dataset':dataset,'rows':len(data),'input_sha256':hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),
          'steps':records,'status':'executed'}
    (out/'run_summary.json').write_text(json.dumps(meta,indent=2,default=str))
    return meta
