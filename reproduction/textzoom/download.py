"""Fetch the five official TextZoom LMDB files; keep source IDs and hashes."""
import hashlib,json
from pathlib import Path
import gdown
ROOT=Path(__file__).resolve().parents[2]
FILES={'test/easy':'1PHaoh-VdLBk1NgjsNag21rSpQeJKpurr','test/hard':'1751l97_mFPf0G-C9PeNiVlzNttUrsCUD','test/medium':'1KOAisCLPcw4cuar7d2GHNJQpfYijjcFB','train1':'1DZe401xdynf72a0d5qisXCl9MXGuUxBw','train2':'1fXox7wBuWT28mQrVmq0FW1k8aMT4s6tn'}
def main():
    result={'source':'https://github.com/WenjiaWang0312/TextZoom','drive_folder':'1WRVy-fC_KrembPkaI68uqQ9wyaptibMh','files':[]}
    for split,file_id in FILES.items():
        path=ROOT/'data/TextZoom'/split/'data.mdb';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            partial=path.with_suffix('.mdb.part')
            downloaded=gdown.download(id=file_id,output=str(partial),resume=True,quiet=False,retries=12,timeout=(15,45))
            if downloaded is None:raise RuntimeError(f'Download did not finish: {split}')
            assert partial.exists() and partial.stat().st_size>4096
            partial.replace(path)
        path.chmod(0o644)
        result['files'].append({'split':split,'google_drive_id':file_id,'bytes':path.stat().st_size,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()})
        print('READY',split,path.stat().st_size,flush=True)
    out=ROOT/'reproduction/results/textzoom';out.mkdir(parents=True,exist_ok=True)
    (out/'download-manifest.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
