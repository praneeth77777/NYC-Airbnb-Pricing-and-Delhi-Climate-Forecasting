"""Execute notebooks with outputs; errors stop the run and remain visible in a log."""
from pathlib import Path
import sys, time, os
import nbformat
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

root=Path(__file__).resolve().parent
os.chdir(root)
names=sys.argv[1:] or ['01_airbnb_preparation.ipynb','02_climate_preparation.ipynb']
for name in names:
    p=root/'notebooks'/name
    nb=nbformat.read(p,as_version=4)
    started=time.time()
    print('EXECUTING',name,flush=True)
    # In-process IPython executes real Python and captures real rich outputs.
    # The host restricts Jupyter's random TCP ports, so no ZMQ kernel is used.
    shell=InteractiveShell.instance()
    shell.reset(new_session=False)
    import matplotlib
    matplotlib.use('module://matplotlib_inline.backend_inline')
    from matplotlib_inline.backend_inline import configure_inline_support
    configure_inline_support(shell,'inline')
    count=0
    try:
        for cell in nb.cells:
            if cell.cell_type!='code':continue
            count+=1;cell.execution_count=count;cell.outputs=[]
            print('CELL',count,cell.source.splitlines()[0][:80],flush=True)
            with capture_output() as captured:
                result=shell.run_cell(cell.source,store_history=False)
            if captured.stdout:cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
            if captured.stderr:cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
            for o in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output('display_data',data=o.data,metadata=o.metadata))
            nbformat.write(nb,p)
            err=result.error_before_exec or result.error_in_exec
            if err:raise err
        nb.metadata['execution']={'engine':'in-process IPython','real_execution':True,'reason':'host restricts random Jupyter TCP ports'}
    finally:nbformat.write(nb,p)
    body,_=HTMLExporter().from_notebook_node(nb)
    dest=root/'reports'/p.with_suffix('.html').name;dest.parent.mkdir(exist_ok=True);dest.write_text(body,encoding='utf-8')
    print('COMPLETED',name,round(time.time()-started,1),'seconds',flush=True)
