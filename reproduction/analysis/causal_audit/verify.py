"""Cross-check published accounting and immutable inputs; CPU/read-only."""
import collections
import csv
from reproduction.analysis.causal_audit.common import ROOT,OUT,read,save,sha
from reproduction.analysis.causal_audit.literature import FIELDS


def main():
    finished=read(OUT/'completion.json');pairs=read(OUT/'paired-database.json')
    assert len(pairs['pairs'])==157 and len(pairs['groups'])==84
    assert len({(r['candidate_folder'],r['control_folder']) for r in pairs['pairs']})==157
    for r in pairs['pairs']:
        assert r['predicted_characters_change']==r['insertions_change']-r['deletions_change']
        if r['grade'].startswith('A:'):
            t=r['checks']['teacher']
            assert all(not t[s] or t[s+'_frozen'] is True for s in ['candidate','control'])
    for g in pairs['groups']:
        assert len(g['seeds'])==len(set(g['seeds']))
    topo=read(OUT/'blank-topology.json');scan=read(OUT/'blank-counterfactual.json')
    assert len(topo['per_image'])==24219 and len(scan['rows'])==594
    for r in topo['per_image']:
        assert r['raw_collapsed_characters']==r['nonblank_frames']-r['repeated_frames_removed']
        assert r['normalized_predicted_characters']==len(r['prediction'])
        assert abs(r['mean_blank']+r['nonblank_mass']-1)<1e-12
    for r in scan['rows']:
        assert r['edits']==r['deletions']+r['substitutions']+r['insertions']
        assert r['predicted_characters']-r['characters']==r['insertions']-r['deletions']
    assert all(sha(ROOT/p)==digest for p,digest in scan['cache_sha256'].items())
    jobs=[read(p) for p in sorted((OUT/'gradient-jobs').glob('*.json'))]
    assert len(jobs)==15 and sum(len(j['samples']) for j in jobs)==3840
    checkpoints={r['code']:r['checkpoint'] for r in read(ROOT/'reproduction/results/blank-audit-20261113/protocol.json')['task_b']+
                read(ROOT/'reproduction/results/blank-audit-20261113/protocol.json')['controls']}
    # Use each job's explicit code and seed; the historical protocol has per-seed paths.
    old=read(ROOT/'reproduction/results/blank-audit-20261113/protocol.json')
    checkpoint_map={(r['code'],r['seed']):r['checkpoint'] for r in old['task_b']+old['controls']}
    for p,j in zip(sorted((OUT/'gradient-jobs').glob('*.json')),jobs):
        r=j['summary'][0]
        assert j['no_optimizer_update'] and j['source_sha256']==sha(ROOT/'reproduction/analysis/causal_audit/gradients.py')
        assert all(a['student_state_restored'] and a['no_optimizer_created'] and a['no_parameter_grads_accumulated'] for a in j['audits'])
        assert sha(ROOT/checkpoint_map[r['code'],r['seed']])==j['checkpoint_sha256']
    lit=read(OUT/'literature/method-audit.json')
    assert len(lit['rows'])==48 and all(all(k in r for k in FIELDS) for r in lit['rows'])
    assert lit['coverage']['selected']==40 and lit['coverage']['indexed_fulltexts']==39
    assert not read(OUT/'gradient-final-gpu-release.json')['processes_on_diagnostic_gpu']
    # This verifier is added after report generation; all earlier recorded sources
    # must match, while the verifier records its own version below.
    assert all(sha(ROOT/'reproduction/analysis/causal_audit'/p)==digest for p,digest in finished['source_sha256'].items())
    hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()
        and p.name not in ['artifact-manifest.json','verification.json']
        and 'literature/downloads/' not in str(p.relative_to(OUT))
        and p.suffix not in ['.txt'] and p.name not in ['zotero-bundle.json','zotero-inventory.json']}
    save('artifact-manifest.json',dict(artifacts=hashes,private_fulltexts_excluded=True,
        raw_topology='Local derived39MB JSON retained and hashed; excluded fromGit, reproducible from preserved caches.'))
    save('verification.json',dict(status='passed',no_training=True,cache_hashes_checked=len(scan['cache_sha256']),
        checkpoint_hashes_checked=len(jobs),gradient_updates=0,fulltext_publication=False,
        invariants=['paired prediction length identity','CTC collapse identity','all-grid CER S/D/I and length accounting',
          'checkpoint/cache SHA preservation','gradient state/buffer restoration','literature48 schema','diagnostic GPU released'],
        verifier_sha256=sha(__file__)))
    print('VERIFIED 157 pairs;24219 endpoint paths;594 decoder rows;15 unchanged checkpoint files;48 literature records')


if __name__=='__main__':main()
