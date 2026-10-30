"""Official SVTRv2 architectures, CTC checkpoint extraction and data configuration."""
import copy
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from openrec.modeling import build_model
from openrec.postprocess.ctc_postprocess import CTCLabelDecode

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config(size='tiny', stage=1):
    cfg = yaml.safe_load((ROOT / f'weights/{size}/config.yml').read_text())
    cfg['Global'].update(seed=42, distributed=False, use_tensorboard=False,
                         pretrained_model=None, checkpoints=None,
                         save_epoch_step=[0, 1], eval_batch_step=[0, 500],
                         eval_epoch_step=[0, 1])
    for split, prefix in [('Train', 'Union14M-L-LMDB-Filtered'), ('Eval', 'evaluation')]:
        ds = cfg[split]['dataset']
        ds['data_dir_list'] = [str(ROOT / 'data' / prefix / Path(p).name)
                               for p in ds['data_dir_list']]
        cfg[split]['loader']['num_workers'] = 4
    cfg['Eval']['dataset']['name'] = 'RatioDataSetTVResizeTest'
    if stage == 1:
        cfg['Train']['loader']['max_ratio'] = 4
        cfg['Architecture']['Decoder'] = {'name': 'RCTCDecoder'}
        cfg['Loss'] = {'name': 'CTCLoss', 'zero_infinity': True}
        cfg['PostProcess'] = {'name': 'CTCLabelDecode'}
        cfg['Metric'] = {'name': 'RecMetric', 'main_indicator': 'acc', 'is_filter': True}
        for split in ['Train', 'Eval']:
            transforms = cfg[split]['dataset']['transforms']
            cfg[split]['dataset']['transforms'] = [
                {'CTCLabelEncode': {'character_dict_path': cfg['Global']['character_dict_path'],
                                    'use_space_char': False, 'max_text_length': 25}}
                if 'GTCLabelEncode' in op else
                {'KeepKeys': {'keep_keys': ['image', 'label', 'length']}}
                if 'KeepKeys' in op else op for op in transforms]
    return cfg


def ctc_model(size='tiny', checkpoint=None):
    cfg = config(size, stage=1)
    decode = CTCLabelDecode(cfg['Global']['character_dict_path'], False)
    architecture = copy.deepcopy(cfg['Architecture'])
    architecture['Decoder']['out_channels'] = decode.get_character_num()
    model = build_model(architecture)
    if checkpoint:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = payload.get('state_dict', payload)
        state = {k.replace('decoder.ctc_decoder.', 'decoder.'): v
                 for k, v in state.items() if not k.startswith('decoder.gtc_decoder.')}
        model.load_state_dict(state, strict=True)
    return model, cfg, decode
