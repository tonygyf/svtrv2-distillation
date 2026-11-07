"""Training-only, one-step-lagged student/teacher advantage controller."""
import math

class StudentAdaptiveController:
    """EMA of teacher-only and student-only correct rates; apply to the next batch.

    This is a candidate design, not evidence that either group is causally helped
    or harmed by KD. Labels used here are training labels only.
    """
    def __init__(self,decay=.95,min_factor=.5):
        if not 0<=decay<1 or not 0<=min_factor<=1:raise ValueError('Invalid controller settings')
        self.decay=float(decay);self.min_factor=float(min_factor);self.steps=0
        self.teacher_only_ema=0.;self.student_only_ema=0.
    def factor(self):
        total=self.teacher_only_ema+self.student_only_ema
        if total<=1e-12:return 1.
        return self.min_factor+(1-self.min_factor)*self.teacher_only_ema/total
    def observe(self,teacher_only,student_only,count):
        if not isinstance(count,int) or count<1 or not 0<=teacher_only<=count or not 0<=student_only<=count or teacher_only+student_only>count:
            raise ValueError('Invalid disjoint training-batch counts')
        need=teacher_only/count;risk=student_only/count
        if self.steps==0:self.teacher_only_ema=need;self.student_only_ema=risk
        else:
            self.teacher_only_ema=self.decay*self.teacher_only_ema+(1-self.decay)*need
            self.student_only_ema=self.decay*self.student_only_ema+(1-self.decay)*risk
        self.steps+=1
    def state_dict(self):return dict(decay=self.decay,min_factor=self.min_factor,steps=self.steps,teacher_only_ema=self.teacher_only_ema,student_only_ema=self.student_only_ema)
    def load_state_dict(self,state):
        if set(state)!={'decay','min_factor','steps','teacher_only_ema','student_only_ema'} or state['decay']!=self.decay or state['min_factor']!=self.min_factor:raise ValueError('Controller state/config mismatch')
        if not isinstance(state['steps'],int) or state['steps']<0 or any(not math.isfinite(state[k]) or not 0<=state[k]<=1 for k in ['teacher_only_ema','student_only_ema']):raise ValueError('Invalid controller state')
        self.steps=state['steps'];self.teacher_only_ema=state['teacher_only_ema'];self.student_only_ema=state['student_only_ema']
