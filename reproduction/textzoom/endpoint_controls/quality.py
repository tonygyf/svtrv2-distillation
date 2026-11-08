"""Fixed endpoint controls; main LR and all optimization rules remain unchanged."""
from reproduction.textzoom.staged_aux.quality import intermediate,phase_for
COURSES={'hr-lr-mr':('HR','LR','MR'),'mr-lr-hr':('MR','LR','HR'),'hr-mr-hr':('HR','MR','HR')}

def auxiliary_input(hr,lr,epoch,fraction,course,sample_ids,lookup,table):
    if course not in COURSES or not 1<=epoch<=30:raise ValueError('Invalid endpoint course/epoch')
    if hr.shape!=lr.shape or len(hr)!=len(sample_ids):raise ValueError('Paired image/sample shapes differ')
    domain=COURSES[course][phase_for(epoch)-1]
    value=hr if domain=='HR' else intermediate(hr,fraction) if domain=='MR' else lr
    return value,{k:len(hr) if k==domain else 0 for k in ['HR','MR','LR']},domain

def code_for(course):return 'End-'+{'hr-lr-mr':'HLM','mr-lr-hr':'MLH','hr-mr-hr':'HMH'}[course]
