from pathlib import Path
import nbformat as nbf
root=Path(__file__).resolve().parent
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
cells=[M('''# Part 2 — Agentic EDA with AI Data Science Team
Praneeth Kalangi · CMPE 255

**Question:** Can an EDA agent produce useful, inspectable first-pass analysis for the same two datasets?

The professor's linked deck lists AI Data Science Team on slides 225–226. This notebook inspects real recorded calls made by that library's `EDAToolsAgent` using a local Qwen3-1.7B model. It includes the exact prompts, tool calls, unedited responses, figures, and automatic reports. The agent, not the student manually writing each statistic, invokes the EDA tools.

**Execution disclosure:** the default notebook path reads recorded inference evidence and is explicitly a replay. The live inference was executed separately by `run_local_agent.py`, which preserves the original messages under `outputs/agent/`. Set the live-run flag below only when the separate agent environment and a model endpoint are available. No inference is mocked or replaced by a hard-coded answer.'''),C('''
from pathlib import Path
import json, sys
from IPython.display import display, Markdown, Image, HTML
ROOT=Path.cwd()
while not (ROOT/'src'/'agent_workflow.py').exists():
    if ROOT.parent==ROOT:raise FileNotFoundError('Run inside the extracted repository')
    ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
DO_LIVE=False
if DO_LIVE:
    from src.agent_workflow import run_agent
    for dataset in ['airbnb','climate']:run_agent(dataset)
else:print('EVIDENCE REPLAY: displaying the saved real agent runs, not fresh inference.')
'''),M('''## 1. User journey and agent code

Open the raw dataset, ask for an overview, inspect the statistics tools, request missingness figures, then request a Sweetviz report. Each request runs a bounded agent loop. Training data is injected into graph state; the language model receives tool observations and uses them to compose the answer. Direct Airbnb person identifiers are removed before agent use.

The model is local; no provider API key is embedded. The local server implements a compatible chat/tool-call interface. This design uses one EDA agent and multiple tools, not an experiment with multiple independent agents.'''),C('''
source=(ROOT/'src/agent_workflow.py').read_text()
print(source)
'''),M('''## 2. Airbnb: prompts, real tool calls, and answers

The agent analyzes the full eligible training partition after removing listing and host identifiers and names. It does not inspect held-out test labels. The final prose below is deliberately unedited. Tool errors, if present, remain in the original trace. Compare every numerical claim with the tool observation before accepting it.'''),C('''
def inspect_run(dataset):
    out=ROOT/'outputs/agent'/dataset
    summary=json.loads((out/'run_summary.json').read_text())
    print('Tool:',summary['tool'],'| Model:',summary['model_family'],'| Rows:',summary['rows'],'| Status:',summary['status'])
    for step in [1,2,3]:
        trace=json.loads((out/f'step_{step}_trace.json').read_text())
        display(Markdown(f"### Request {step}\\n{trace['user_prompt']}"))
        print('Recorded tool calls:',trace['tool_calls'],'| Seconds:',trace['seconds'])
        for msg in trace['messages']:
            if msg.get('tool_calls'):
                print('ASSISTANT TOOL CALLS:',json.dumps(msg['tool_calls'],indent=2))
            if msg.get('type')=='tool':
                text=str(msg.get('content',''))
                display(Markdown('**Tool observation (first 3,500 characters):**\\n\\n```text\\n'+text[:3500]+'\\n```'))
                if len(text)>3500:print('Observation abbreviated for display only; full text retained in trace JSON.')
        display(Markdown('**Unedited agent answer:**\\n\\n'+str(trace['final_answer'])))
    for image in sorted(out.glob('*.png')):
        print(image.name);display(Image(filename=str(image),width=800))
    for report in sorted(out.glob('*.html')):print('Generated HTML report:',report.relative_to(ROOT))
    return summary

airbnb=inspect_run('airbnb')
'''),M('''## 3. Climate: raw completeness is not physical validity

This run uses only the pre-2016 training period. It has no pressure violations under the declared 870–1085 hPa screen. The pressure errors found in Part 1 occur in 2016–2017, outside the agent's input, so their absence from its answer is not a missed finding. A clean early window does not certify later data. Distinguish the tool's descriptive statistics from the model's unsupported claim that the data is evenly distributed with no outliers.'''),C("climate=inspect_run('climate')"),M('''## 4. Compare agent output with independently verified facts

The following calculations verify a small set of factual claims after the agent has finished. They are review checks, not a substitute for agentic analysis. They do not manufacture tool calls or rewrite the original answers.'''),C('''
import pandas as pd
a=pd.read_csv(ROOT/'data/raw/AB_NYC_2019.csv')
manifest=pd.read_csv(ROOT/'outputs/airbnb/split_manifest.csv')
a=a.loc[manifest.loc[manifest.partition=='train','source_row']]
c=pd.read_csv(ROOT/'data/raw/DailyDelhiClimateTrain.csv');c=c.loc[c.date<'2016-01-01']
facts=pd.DataFrame([
 {'dataset':'airbnb','check':'training rows','value':len(a)},
 {'dataset':'airbnb','check':'missing reviews_per_month','value':a.reviews_per_month.isna().sum()},
 {'dataset':'airbnb','check':'median asking price USD','value':a.price.median()},
 {'dataset':'climate','check':'pre-2016 rows','value':len(c)},
 {'dataset':'climate','check':'explicit missing cells','value':c.isna().sum().sum()},
 {'dataset':'climate','check':'pressure outside 870–1085 hPa','value':(~c.meanpressure.between(870,1085)).sum()},
 {'dataset':'climate','check':'maximum raw pressure','value':c.meanpressure.max()},
])
facts.to_csv(ROOT/'outputs/agent/independent_fact_checks.csv',index=False);display(facts)
review=ROOT/'docs/AGENT_REVIEW.md'
if review.exists():display(Markdown(review.read_text()))
'''),M('''## 5. What this comparison establishes

The agent accelerates schema review, descriptive summaries, missingness plots, and an initial profiling report. Saving tool calls makes its behavior inspectable. It does not automatically validate sensor units, prevent forecasting leakage in a downstream model, establish causality, or decide whether an unusual listing is fraudulent.

Part 1 applies explicit domain and evaluation decisions. Part 2 delegates the first pass to a listed agent tool, then checks the claims. The saved answers are evidence of the run, not a claim that every statement is correct. See `docs/AGENT_SETUP.md` for local inference and `docs/USER_JOURNEYS.md` for a fresh-run demonstration.''')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
nbf.write(nb,root/'notebooks/03_agentic_eda.ipynb')
