"""Normalization-slot registry for the cross-structure validation.

Claim under test (from SMTR × FocalSVTR, results/replacement-ltb):
    In DETR-style STR decoders, normalization on the CONTENT/KV side
    (prompt tokens, vision memory entering the matching attention) is the
    load-bearing position; query-side norms matter less. Replacing the
    load-bearing LayerNorm with DyT helps (LTB-dev paired +2.02 pp; formal
    LTB diagnostic paired +2.34 pp, three buckets positive).

Sides follow SMTR's taxonomy:
    query          norm applied to attention queries before matching (SMTR normq1/normq2)
    content_kv     norm applied to prompt/substring content forming K,V (SMTR normkv1)
    vision_memory  norm applied to visual features entering cross-attention (SMTR normkv2)
    residual       residual-branch norms (post-norm after attn / FFN)
    positional     positional-branch norms (CDistNet positional stream)

Every path below was produced by `run_ablation.py --mode scan` on the loaded
architecture on 2026-12-01 (CPU, no weights): `*` expands to layer indices.
Read the scan JSONs in results/ before trusting a side label.
"""

REGISTRY = {
    'parseq': {
        'source': 'openrec/modeling/decoders/parseq_decoder.py',
        'scan': 'results/scan-parseq.json',
        'decoder_class': 'DETR-style (pre-norm), closest analog to SMTR',
        'slots': [
            dict(side='query', path='decoder.decoder.layers.*.norm_q',
                 note='query_norm before the self/cross-attention stack'),
            dict(side='content_kv', path='decoder.decoder.layers.*.norm_c',
                 note='content_norm on the prompt content stream — SMTR normkv1 analog'),
            dict(side='residual', path='decoder.decoder.layers.*.norm1',
                 note='pre-norm on tgt before cross_attn(norm1(tgt), memory, memory)'),
            dict(side='residual', path='decoder.decoder.layers.*.norm2',
                 note='pre-norm before the FFN'),
            dict(side='final', path='decoder.decoder.norm',
                 note='decoder output norm before the classifier'),
        ],
        'vision_memory': None,
        'note': 'memory (vision) enters cross-attention un-normalized; there is no '
                'vision-side slot. The direct query-vs-content comparison is testable here.',
    },
    'nrtr': {
        'source': 'openrec/modeling/decoders/nrtr_decoder.py (TransformerBlock)',
        'scan': 'results/scan-nrtr.json',
        'decoder_class': 'TRBA/DETR-hybrid post-norm blocks',
        'slots': [
            dict(side='residual', path='decoder.decoder.*.norm1', note='post-norm after self-attn'),
            dict(side='residual', path='decoder.decoder.*.norm2', note='post-norm after cross-attn (query side)'),
            dict(side='residual', path='decoder.decoder.*.norm3', note='post-norm after MLP'),
        ],
        'vision_memory': None,
        'note': 'all norms are residual post-norms; no pre-attention KV norm exists. '
                'NRTR tests the residual-norm→DyT variant only.',
    },
    'matrn': {
        'source': 'openrec/modeling/decoders/matrn_decoder.py (reuses nrtr TransformerBlock)',
        'scan': 'results/scan-matrn.json',
        'decoder_class': 'dual-branch masked transformer',
        'slots': [
            dict(side='residual', path='decoder.language.decoder.*.norm2', note='post-norm after cross-attn'),
            dict(side='residual', path='decoder.language.decoder.*.norm3', note='post-norm after MLP'),
            dict(side='residual', path='decoder.semantic_visual.model1.*.norm1', note='semantic-visual branch'),
            dict(side='residual', path='decoder.semantic_visual.model1.*.norm3', note='semantic-visual branch'),
        ],
        'vision_memory': None,
        'note': 'same post-norm layout as NRTR in the language branch; no KV-side slot.',
    },
    'abinet': {
        'source': 'openrec/modeling/decoders/abinet_decoder.py (reuses nrtr TransformerBlock)',
        'scan': 'results/scan-abinet.json',
        'decoder_class': 'iterative language decoder + alignment fusion',
        'slots': [
            dict(side='residual', path='decoder.language.decoder.*.norm2', note='post-norm after cross-attn'),
            dict(side='residual', path='decoder.language.decoder.*.norm3', note='post-norm after MLP'),
        ],
        'vision_memory': None,
        'note': 'language decoder is NRTR post-norm; vision fusion path has no decoder norm.',
    },
    'cdistnet': {
        'source': 'openrec/modeling/decoders/cdistnet_decoder.py (MDCDP)',
        'scan': 'results/scan-cdistnet.json',
        'decoder_class': 'position-aware multi-domain CDP',
        'slots': [
            dict(side='residual', path='decoder.mdcdp.layers_pos.*.norm1', note='positional stream block'),
            dict(side='residual', path='decoder.mdcdp.layers_pos.*.norm3', note='positional stream block'),
            dict(side='residual', path='decoder.mdcdp.layers2.*.norm2', note='visual stream block'),
            dict(side='residual', path='decoder.mdcdp.layers2.*.norm3', note='visual stream block'),
            dict(side='residual', path='decoder.mdcdp.layers3.*.norm2', note='text stream block'),
            dict(side='residual', path='decoder.mdcdp.layers3.*.norm3', note='text stream block'),
            dict(side='positional', path='decoder.positional_branch.norm2', note='positional branch output'),
        ],
        'vision_memory': None,
        'note': 'three MDCDP streams; sides need per-stream confirmation before ablation.',
    },
    'cppd': {
        'source': 'openrec/modeling/decoders/cppd_decoder.py',
        'scan': 'results/scan-cppd.json',
        'decoder_class': 'NAR parallel position/char prediction',
        'slots': [
            dict(side='residual', path='decoder.char_node_decoder.*.norm1', note='char-node block residual norm'),
            dict(side='residual', path='decoder.char_node_decoder.*.norm2', note='char-node block FFN norm'),
            dict(side='residual', path='decoder.pos_node_decoder.*.norm1', note='pos-node block residual norm'),
            dict(side='residual', path='decoder.pos_node_decoder.*.norm2', note='pos-node block FFN norm'),
            dict(side='residual', path='decoder.edge_decoder.*.norm1', note='edge block residual norm'),
            dict(side='residual', path='decoder.edge_decoder.*.norm2', note='edge block FFN norm'),
        ],
        'vision_memory': None,
        'note': 'attention projections carry no pre-attention norm; all norms are residual-style. '
                'CPPD is an NAR data point for the residual→DyT variant, not a KV-side test.',
    },
    'sar': {
        'source': 'openrec/modeling/decoders/sar_decoder.py',
        'scan': 'results/scan-sar.json',
        'decoder_class': '2D-attention AR decoder',
        'slots': [],
        'vision_memory': None,
        'note': 'scan found ZERO LayerNorm nodes inside the decoder — SAR cannot test the '
                'proposition. Recorded as a negative data point, do not ablate.',
    },
}

# Models that can test the direct query-vs-content claim (pre-attention norms).
KV_SIDE_TESTABLE = ('parseq',)
# Models testing the residual-norm → DyT variant.
RESIDUAL_TESTABLE = ('nrtr', 'matrn', 'abinet', 'cdistnet', 'cppd')


def scan_norms(module, prefix=''):
    """Yield (qualified_name, module) for every LayerNorm-like node."""
    from torch import nn
    targets = [nn.LayerNorm, nn.GroupNorm]
    if hasattr(nn, 'RMSNorm'):
        targets.append(nn.RMSNorm)
    for name, child in module.named_modules():
        if isinstance(child, tuple(targets)):
            yield f'{prefix}{name}', child


def expand_path(model, path):
    """Expand a registry path with '*' segments to actual module names."""
    import re
    names = dict(scan_norms(model))
    parts = ['[0-9]+' if part == '*' else re.escape(part) for part in path.split('.')]
    pattern = '^' + '\\.'.join(parts) + '$'
    return sorted(name for name in names if re.match(pattern, name))


def resolve_slots(model, decoder, wanted=None):
    """Map registry slots to actual modules via wildcard expansion."""
    found = dict(scan_norms(model))
    resolved = []
    for entry in REGISTRY[decoder]['slots']:
        names = expand_path(model, entry['path'])
        for name in names:
            if wanted and not any(w in name for w in wanted):
                continue
            resolved.append(dict(name=name, side=entry['side'], group=entry['path'],
                                 module=found[name], note=entry.get('note', '')))
    return resolved
