"""Push each newly completed classification batch while inference runs in screen."""
import argparse
from pathlib import Path
import time

from publish_results import publish
from refresh_results import refresh


def watch(experiment, interval=30):
    last_published = -1
    while True:
        count = len(list((experiment / 'run/cases').glob('*/classification_result.json')))
        exited = (experiment / 'screen_exit_code.txt').is_file()
        if count > last_published or exited:
            try:
                refresh(experiment, finalize=exited)
                publish(experiment, push=True)
                last_published = count
                print(f'PUSHED: {count}/16 B2 classifications; runner exited={exited}', flush=True)
                if exited:
                    return
            except (OSError, ValueError, RuntimeError) as error:
                print(f'Publication waiting: {type(error).__name__}: {error}', flush=True)
            except Exception as error:
                print(f'Publication retry: {type(error).__name__}', flush=True)
        time.sleep(interval)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    watch(args.experiment.resolve())
