"""One training-only lambda calibration, fixed before all five seed outcomes."""
import hashlib,json,math
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import digest,encode,ctc
from reproduction.textzoom.reliability import sequence_confidence
from reproduction.textzoom.feature_distillation import weighted_feature_loss
from reproduction.textzoom.e3_pilot import save,sha

OUT=ROOT/'reproduction/results/textzoom/fd-five'

def main():
    seed_everything(20261105);teacher_path=ROOT/'weights/tiny/best.pth'
    student,_,decode=ctc_model('tiny',teacher_path);student=student.cuda().train()
    teacher,_,_=ctc_model('tiny',teacher_path);teacher=teacher.cuda().eval().requires_grad_(False)
    initial=digest(student);teacher_hash=digest(teacher);sc={};tc={}
    student.encoder.register_forward_hook(lambda m,i,o:sc.update(features=o))
    teacher.encoder.register_forward_hook(lambda m,i,o:tc.update(features=o.detach()))
    teacher.decoder.fc.register_forward_hook(lambda m,i,o:tc.update(logits=o.detach()))
    loader=DataLoader(Pairs('train'),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(20261105),num_workers=4)
    records=[];sample_ids=[];first=None
    with torch.no_grad():
        for index,batch in enumerate(loader):
            if index==8:break
            if first is None:first={k:v[:8] for k,v in batch.items()}
            labels,lengths=encode(batch['train_label'],decode.character,'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=student(batch['lr'].cuda());teacher(batch['hr'].cuda())
            fs,ft=sc.pop('features'),tc.pop('features');weights=sequence_confidence(tc.pop('logits'))
            supervised=ctc(logits,labels,lengths).mean();fd=weighted_feature_loss(fs,ft,weights)
            records.append({'batch':index,'samples':len(weights),'ctc':float(supervised),'fd':float(fd),'student_feature_shape':list(fs.shape),'teacher_feature_shape':list(ft.shape),'student_input_shape':list(batch['lr'].shape),'teacher_input_shape':list(batch['hr'].shape)})
            sample_ids.extend(batch['id'])
    ctc_mean=sum(r['ctc'] for r in records)/len(records);fd_mean=sum(r['fd'] for r in records)/len(records)
    if not math.isfinite(fd_mean) or fd_mean<=1e-8:raise ValueError('Degenerate FD calibration; do not launch a search')
    weight=ctc_mean/fd_mean
    # Diagnose gradient magnitudes without changing the loss-based lambda rule.
    labels,lengths=encode(first['train_label'],decode.character,'cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):logits=student(first['lr'].cuda())
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(first['hr'].cuda())
    supervised=ctc(logits,labels,lengths).mean();fd=weighted_feature_loss(sc.pop('features'),tc.pop('features'),sequence_confidence(tc.pop('logits')))
    params=list(student.encoder.parameters())
    grad_ctc=torch.autograd.grad(supervised,params,retain_graph=True)
    grad_fd=torch.autograd.grad(weight*fd,params)
    norm=lambda grads:sum(float(g.float().square().sum()) for g in grads)**.5
    nc,nf=norm(grad_ctc),norm(grad_fd)
    assert nf>0 and math.isfinite(nf) and digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
    data={'status':'complete','calibration_seed':20261105,'source':'train only; first8 batches from a fixed shuffled loader; 1024 images; no optimizer step','samples':len(sample_ids),'sample_ids_sha256':hashlib.sha256('\n'.join(sample_ids).encode()).hexdigest(),'student_initial_sha256':initial,'teacher_state_sha256':teacher_hash,'teacher_checkpoint_sha256':sha(teacher_path),'lambda_rule':'mean initial supervised CTC / mean confidence-weighted feature cosine distance; no rounding or search','lambda':weight,'mean_initial_ctc':ctc_mean,'mean_initial_fd':fd_mean,'nominal_scaled_fd':weight*fd_mean,'feature_layout':'B,C,H,W; channel cosine at corresponding grid locations; same resolution verified, interpolation unused','batches':records,'probe_samples':8,'ctc_encoder_gradient_norm':nc,'scaled_fd_encoder_gradient_norm':nf,'gradient_ratio_fd_over_ctc':nf/nc,'teacher_unchanged':True,'new_parameters':0}
    save(OUT/'calibration.json',data);print(json.dumps(data,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
