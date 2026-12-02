"""Package validated repository content, excluding runtime caches and model assets."""
from pathlib import Path
import zipfile,json

root=Path(__file__).resolve().parent
report=json.loads((root/'verification_report.json').read_text())
if report.get('local_artifacts')!='passed':raise RuntimeError('Run artifact verification before packaging')
dest=root.parent/'CMPE255_Data_Preparation_Parts_1_and_2.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(root.rglob('*')):
        if not p.is_file():continue
        relative=p.relative_to(root)
        if any(part in {'__pycache__','.git','.ipynb_checkpoints','build_video'} or part.startswith('.venv') for part in relative.parts):continue
        if p.suffix in {'.pyc','.gguf','.onnx','.wav','.key'} or p.name=='.env':continue
        z.write(p,arcname=str(Path(root.name)/relative))
with zipfile.ZipFile(dest) as z:
    broken=z.testzip()
    if broken:raise RuntimeError('Archive CRC failure: '+broken)
    print(json.dumps({'archive':str(dest),'bytes':dest.stat().st_size,'files':len(z.namelist()),'publication_ready':report['publication_ready']},indent=2))
