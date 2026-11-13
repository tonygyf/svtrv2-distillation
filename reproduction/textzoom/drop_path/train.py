"""Run the historical E1/Dual LR entry unchanged with an isolated DropPath switch."""
import argparse,sys
from openrec.modeling.common import DropPath
from reproduction.textzoom.aligned import train as single
from reproduction.textzoom.domain_transfer import train as dual


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--branch',choices=['e1','dual'],required=True)
    parser.add_argument('--drop-path',choices=['default','zero'],required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();entry=single if args.branch=='e1' else dual
    original=entry.official_components
    def components():
        model,loss,decoder,cfg=original()
        paths=[m for m in model.modules() if isinstance(m,DropPath)]
        assert len(paths)==11 and max(m.drop_prob for m in paths)==.1
        if args.drop_path=='zero':
            for m in paths:m.drop_prob=0.
            cfg['Architecture']['Encoder']['drop_path_rate']=0.
        return model,loss,decoder,cfg
    entry.official_components=components
    name='DP'+('Default' if args.drop_path=='default' else 'Zero')+'-'+('E1' if args.branch=='e1' else 'DualLR')
    entry.code_for=(lambda *unused:name)
    branch=['--policy','supervised'] if args.branch=='e1' else ['--auxiliary','lr']
    sys.argv=[entry.__file__]+branch+['--seed',str(args.seed),'--output',args.output]
    entry.main()


if __name__=='__main__':main()
