"""Audit original source, checkpoint extraction and TextZoom contracts without fitting."""
import copy,json,subprocess
import torch,yaml
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.train import ctc,encode
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.e3_pilot import save,sha
from openrec.modeling import build_model
from openrec.postprocess import build_post_process
from openrec.preprocess.ctc_label_encode import CTCLabelEncode
from openrec.losses.ctc_loss import CTCLoss
from openrec.optimizer import param_groups_weight_decay
from openrec.metrics.rec_metric import RecMetric

def main():
    torch.set_num_threads(2);torch.manual_seed(47)
    tiny,cfg,dec=ctc_model('tiny',ROOT/'weights/tiny/best.pth');tiny.eval()
    original=yaml.safe_load((ROOT/'weights/tiny/config.yml').read_text())
    post=build_post_process(original['PostProcess'],original['Global']);arch=copy.deepcopy(original['Architecture']);arch['Decoder']['out_channels']=post.get_character_num()
    full=build_model(arch);payload=torch.load(ROOT/'weights/tiny/best.pth',map_location='cpu',weights_only=False);state=payload.get('state_dict',payload)
    full.load_state_dict(state,strict=True);full.eval()
    with torch.inference_mode():
        x=torch.randn(2,3,32,128)
        a=tiny(x);b=full.decoder.ctc_decoder(full.encoder(x));error=float((a-b).abs().max())
    assert error==0
    encoder=CTCLabelEncode(25,str(ROOT/original['Global']['character_dict_path']),False)
    assert encoder.character==dec.character
    labels={}
    for part in ['train','dev']:
        mismatch=[]
        for split,row in Pairs(part).items:
            ref=encoder.encode(row['word']);actual=encoder.encode(row['train_label'])
            if ref!=actual:mismatch.append(f"{split}/{row['index']}")
        assert not mismatch;labels[part]={'images':len(Pairs(part)),'mismatches':mismatch}
    logits=torch.randn(2,12,len(dec.character),requires_grad=True);targets,lengths=encode(['Cat','Books'],dec.character,'cpu')
    source=CTCLoss(zero_infinity=True)(logits,[None,targets,lengths])['loss'];old=ctc(logits,targets,lengths)
    assert torch.allclose(source,(old*lengths).mean())
    a_grad=torch.autograd.grad(source,logits,retain_graph=True)[0];b_grad=torch.autograd.grad(old.mean(),logits)[0]
    opt=param_groups_weight_decay(tiny,.05,tiny.no_weight_decay());ids={id(p) for p in opt[0]['params']}
    skipped=[n for n,p in tiny.named_parameters() if id(p) in ids]
    cases=[('A-B','ab'),('x y','XY'),('O','0'),('','')];metric=RecMetric(is_filter=True)
    metric(([(p,1.) for p,g in cases],[(g,1.) for p,g in cases]));assert metric.correct_num==sum(normalize(p)==normalize(g) for p,g in cases)
    # Compare both greedy decoders on repeats, blanks and a random vocabulary distribution.
    scores=torch.randn(4,20,len(dec.character));ours=decode_logits(scores,dec.character);official=[t for t,c in dec(scores)];assert ours==official
    source_files=['openrec/modeling/encoders/svtrv2_lnconv_two33.py','openrec/modeling/decoders/rctc_decoder.py','openrec/modeling/decoders/smtr_decoder.py','openrec/losses/ctc_loss.py','openrec/optimizer/__init__.py','openrec/optimizer/lr.py','openrec/preprocess/resize.py','openrec/preprocess/ctc_label_encode.py','openrec/preprocess/rec_aug.py','tools/data/ratio_sampler.py','tools/engine/trainer.py']
    upstream=subprocess.check_output(['git','-c',f'safe.directory={ROOT}','rev-parse','upstream/main'],cwd=ROOT,text=True).strip();file_checks=[]
    import hashlib
    for name in source_files:
        data=subprocess.check_output(['git','-c',f'safe.directory={ROOT}','show',f'{upstream}:{name}'],cwd=ROOT)
        h=sha(ROOT/name);file_checks.append({'path':name,'sha256':h,'matches_pinned_upstream':h==hashlib.sha256(data).hexdigest()})
    assert all(x['matches_pinned_upstream'] for x in file_checks)
    result={'status':'passed','scope':'CPU contracts, no training or test inference; not proof of ranking or causality','upstream_commit':upstream,'source_files':file_checks,
        'weights_sha256':sha(ROOT/'weights/tiny/best.pth'),'full_model_tensors':len(state),'ctc_model_tensors':len(tiny.state_dict()),'SGM_tensors_in_checkpoint':sum(k.startswith('decoder.gtc_decoder.') for k in state),'full_model_vs_extracted_ctc_max_output_error':error,
        'character_count_including_blank':len(dec.character),'label_parity':labels,'greedy_decoder_parity':True,'word_metric_parity':True,
        'supervised_loss':{'official':float(source.detach()),'historical_length_normalized':float(old.mean().detach()),'lengths':lengths.tolist(),'matches_official_after_undoing_length_normalization':True,'gradient_norm_official':float(a_grad.norm()),'gradient_norm_historical':float(b_grad.norm())},
        'weight_decay':{'historically_decayed_all_tensors':len(list(tiny.parameters())),'official_exempt_tensor_count':len(skipped),'official_exempt_parameters':skipped},
        'training_recipe':{'official_optimizer':original['Optimizer'],'official_scheduler':original['LRScheduler'],'official_loss':original['Loss'],'official_augmentation':'PARSeqAugPIL','historical_textzoom':'CTC-only, length-normalized CTC, all-parameter AdamW wd=.05, cosine lr1e-4, no PARSeqAugPIL, fixed32x128'},
        'unresolved':['No training effect or causal attribution tested by this audit','User chose SGM restoration; aligned training outcomes remain pending','Pretraining source/scene overlap is not ruled out by exact image hash checks','Previously reused development and test observations are not fresh independent confirmation']}
    save(ROOT/'reproduction/results/textzoom/source-alignment/contracts.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_files','weight_decay','training_recipe']},ensure_ascii=False))
if __name__=='__main__':main()
