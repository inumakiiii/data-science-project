"""Execute using the existing Anaconda kernel and save after every cell."""
from pathlib import Path
import os,sys,time,nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
os.environ.setdefault('IPYTHONDIR',str(ROOT/'.ipython'))
os.environ.setdefault('JUPYTER_RUNTIME_DIR',str(ROOT/'.jupyter/runtime'))
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
p=ROOT/'notebooks/01_project_rerun.ipynb';nb=nbformat.read(p,as_version=4)
client=NotebookClient(nb,timeout=None,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}},record_timing=True)
def before(cell,cell_index,**kwargs):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),f'CELL {cell_index} START',str(cell.source)[:85].replace('\n',' '),flush=True)
def after(cell,cell_index,**kwargs):
    nbformat.write(nb,p)
    for out in cell.get('outputs',[]):
        if out.output_type=='stream':print(out.get('text','')[-1800:],flush=True)
    print(time.strftime('%Y-%m-%d %H:%M:%S'),f'CELL {cell_index} SAVED',flush=True)
client.on_cell_start=before;client.on_cell_executed=after
try:
    client.execute();nbformat.write(nb,p);print('NOTEBOOK COMPLETED',flush=True)
except BaseException:
    nbformat.write(nb,p);raise
