import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from prepare import prepare
from survey import survey
from predict import predict
from plots import plots
from verify import verify
if __name__=='__main__':
    cohort=prepare()
    survey(cohort)
    predict(cohort)
    plots(cohort)
    verify()
