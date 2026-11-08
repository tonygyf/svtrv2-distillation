"""Check pinned validation files and labels without loading any OCR checkpoint."""
import collections,hashlib,json
from pathlib import Path
from PIL import Image
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha

def main():
    out=ROOT/'reproduction/results/textzoom/explore70-v1';register=read(out/'independent-validation-register.json');dest=ROOT/register['path']
    for f in register['files']:assert sha(dest/f['name'])==f['sha256']
    annotations=[json.loads(x) for x in (dest/'test_real.jsonl').read_text().splitlines()]
    images={p.name:p for p in (dest/'images').rglob('*.png')};assert len(images)==len(annotations)==60
    source=read(ROOT/'reproduction/results/textzoom/data-audit.json');known={h for rows in source['splits'].values() for row in rows for h in row['pair_hashes']}
    alphabet=set(''.join((ROOT/'tools/utils/EN_symbol_dict.txt').read_text().splitlines()));rows=[];seen=set();native=[];unsupported=collections.Counter()
    for r in annotations:
        name=Path(r['low_light']).name;assert name in images and name not in seen;seen.add(name);p=images[name];digest=sha(p)
        with Image.open(p) as im:
            rgb=im.convert('RGB');size=rgb.size;pixel=hashlib.sha256(str(size).encode()+rgb.tobytes()).hexdigest()
        missing=sorted(set(r['label'])-alphabet);unsupported.update(missing);native.append(pixel)
        rows.append(dict(id=r['id'],relative_path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest,native_rgb_sha256=pixel,native_size=list(size),raw_label_length=len(r['label']),alphabet_supported=not missing,unsupported_characters=missing,encoded_match_TextZoom=digest in known))
    assert not any(r['encoded_match_TextZoom'] for r in rows),'Quarantine overlap found; do not qualify'
    result=dict(status='metadata_checked_still_quarantined',samples=len(rows),image_annotation_map_verified=True,encoded_TextZoom_matches=0,within_candidate_native_duplicate_groups=sum(n>1 for n in collections.Counter(native).values()),
        alphabet_supported=sum(r['alphabet_supported'] for r in rows),unsupported_character_counts=dict(unsupported),files=rows,scene_ids_available=False,
        model_scores_generated=False,model_inference_allowed=False,limits='Only exact encoded overlap with TextZoom checked. Full pretraining/scene/near-duplicate checks incomplete. Label eligibility checked before model scores; do not silently transliterate Spanish or drop unsupported characters to improve reported accuracy.')
    save(out/'sealed-validation-profile.json',result)
    register.update(annotation_image_mapping_verified=True,alphabet_supported_samples=result['alphabet_supported'],image_manifest='sealed-validation-profile.json',encoded_TextZoom_matches=0)
    save(out/'independent-validation-register.json',register)
    print(json.dumps({k:v for k,v in result.items() if k!='files'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
