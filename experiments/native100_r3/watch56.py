"""Refresh the local viewer for the classification-only MESEC 5.6 run."""
import time
from reclassify56 import EXP, imports, publish, read, validate


def watch():
    imports()
    previous = None
    while True:
        count = len(list((EXP / 'arms/b2/cases').glob('*/classification_result.json')))
        completion = read(EXP / 'completion.json')
        exited = (EXP / 'screen_exit_code.txt').exists()
        signature = (count, completion['status'], exited)
        if signature != previous:
            publish()
            print('LOCAL REVIEW', completion['status'], count, '/100', flush=True)
            previous = signature
        if exited:
            validate()
            print('RUN EXIT', (EXP / 'screen_exit_code.txt').read_text().strip(), flush=True)
            return
        time.sleep(20)


if __name__ == '__main__':
    watch()
