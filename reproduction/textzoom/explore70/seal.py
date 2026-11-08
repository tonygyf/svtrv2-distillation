"""Download a pinned, unscored external candidate; qualification is not assumed."""
import hashlib,json,urllib.request,zipfile
from pathlib import Path,PurePosixPath
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save,sha

REVISION='619e3c1d3bb27135da785b77d3c414a946e37000'
REPO='lumimusta/Low-light_Scene_Text_Dataset'
FILES=['README.md','low_light_test_real.zip','low_light_test_real.txt','test_real.jsonl']

def main():
    dest=ROOT/'data/independent-sealed'/('ESTR-'+REVISION[:8]);dest.mkdir(parents=True,exist_ok=True);source=[]
    for name in FILES:
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}';path=dest/name
        if not path.exists():
            temp=path.with_suffix('.download')
            with urllib.request.urlopen(url,timeout=60) as response,temp.open('wb') as stream:
                while block:=response.read(1024*1024):stream.write(block)
            temp.replace(path)
        source.append(dict(name=name,url=url,bytes=path.stat().st_size,sha256=sha(path)))
    with zipfile.ZipFile(dest/'low_light_test_real.zip') as archive:
        for item in archive.infolist():
            member=PurePosixPath(item.filename)
            if member.is_absolute() or '..' in member.parts or item.file_size>50_000_000:raise ValueError('Unsafe archive member')
        if not (dest/'images').exists():archive.extractall(dest/'images')
    rows=[json.loads(line) for line in (dest/'test_real.jsonl').read_text().splitlines() if line.strip()]
    record=dict(status='quarantined_candidate_not_yet_qualified',dataset='ESTR real-nighttime subset',repository=REPO,revision=REVISION,
        source='https://huggingface.co/datasets/'+REPO,paper='https://arxiv.org/abs/2604.23685',path=str(dest.relative_to(ROOT)),annotation_rows=len(rows),files=source,
        model_inference_allowed=False,model_scores_generated=False,algorithm_selection_allowed=False,
        scope='Cross-illumination candidate, not a large independent realLR confirmation set. No models run and no score-based filtering.',
        pending=['Verify image/annotation mapping and alphabet before any score','Compare native images against TextZoom and available pretraining evidence','Verify scene/session provenance and exposure in other projects','Register final checkpoints, primary comparison and analysis before unsealing'],
        excluded_sources=[dict(dataset='TextZoom test/Common/Union14M/OST',reason='Historical score exposure; not fresh blind tests'),dict(dataset='Local LATeD annotations inspected',reason='Detection polygons only; no transcription, not directly usable for OCR recognition')])
    save(ROOT/'reproduction/results/textzoom/explore70-v1/independent-validation-register.json',record)
    print(json.dumps(dict(status=record['status'],annotation_rows=len(rows),bytes=sum(r['bytes'] for r in source),scores_generated=False),ensure_ascii=False))

if __name__=='__main__':main()
