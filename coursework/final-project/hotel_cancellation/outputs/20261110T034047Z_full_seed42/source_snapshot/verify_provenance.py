"""Offline integrity checks. This script does not fit models or modify results."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
results=[]
for s in json.loads((ROOT/'data/source_manifest.json').read_text()):
    p=ROOT/'data/raw'/f"{s['dataset']}.csv"
    results.append({'item':f"Dataset {s['dataset']}",'expected':s['sha256'],'observed':digest(p),'match':digest(p)==s['sha256']})
latest=ROOT/'outputs/latest_run.txt'
if latest.exists():
    run=ROOT/'outputs'/latest.read_text().strip()
    manifest=json.loads((run/'run_manifest.json').read_text())
    for label,file,key in [('Model/postprocessing source','src/project.py','postprocessing_source_sha256' if 'postprocessing_source_sha256' in manifest else 'code_sha256'),('Protocol','protocol.md','protocol_sha256'),('Source Excel','outputs/01_source_calculations.xlsx','feature_workbook_sha256')]:
        observed=digest(ROOT/file);results.append({'item':label,'expected':manifest[key],'observed':observed,'match':observed==manifest[key]})
    if (run/'artifact_inventory.json').exists():
        for item in json.loads((run/'artifact_inventory.json').read_text()):
            if item['path']=='events.jsonl':continue
            p=run/item['path'];observed=digest(p) if p.exists() else 'MISSING'
            results.append({'item':item['path'],'expected':item['sha256'],'observed':observed,'match':observed==item['sha256']})
print(json.dumps(results,ensure_ascii=False,indent=2))
if not all(r['match'] for r in results):sys.exit(1)
