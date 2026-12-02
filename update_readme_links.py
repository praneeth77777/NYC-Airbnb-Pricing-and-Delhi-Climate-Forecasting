"""Insert real publication URLs into README; never invent public links."""
from pathlib import Path
from urllib.parse import urlparse
import json, re

root=Path(__file__).resolve().parent
links=json.loads((root/'submission_links.json').read_text())
rows=[]
for key,label in [('github_repository_url','Public GitHub repository'),('part1_airbnb_youtube_url','Part 1A: Airbnb code and user journey'),('part1_climate_youtube_url','Part 1B: Climate code and user journey'),('part2_agentic_youtube_url','Part 2: Agentic EDA code and user journey')]:
    value=links[key].strip()
    if value:
        u=urlparse(value)
        hosts={'github.com'} if key=='github_repository_url' else {'youtube.com','www.youtube.com','youtu.be'}
        if u.scheme!='https' or u.hostname not in hosts:raise ValueError(f'Unexpected URL for {key}')
    rows.append(f'| {label} | {"[Open]("+value+")" if value else "Not published yet — add the real URL before submission"} |')
block='<!-- PUBLICATION_LINKS_START -->\n| Deliverable | Public link |\n|---|---|\n'+'\n'.join(rows)+'\n<!-- PUBLICATION_LINKS_END -->'
p=root/'README.md';text=p.read_text();text=re.sub(r'<!-- PUBLICATION_LINKS_START -->.*?<!-- PUBLICATION_LINKS_END -->',lambda _:block,text,flags=re.S);p.write_text(text)
print('Updated publication links. Empty URLs remain explicitly incomplete.')
