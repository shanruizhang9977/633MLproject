from pathlib import Path
import argparse
import fcntl
import json
import subprocess
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data-root', type=Path, default=root / 'datasets')
parser.add_argument('--mode', choices=['all', 'train', 'evaluate'], default='all')
parser.add_argument('--check-archives', action='store_true')
args = parser.parse_args()
data_root = args.data_root.resolve()
archives = {
    'clip_train.tar.gz': root,
    'cc3m_subset_100k.tar.gz': data_root,
    'mscoco_val.tar.gz': data_root,
    'val.tar': data_root / 'imagenet',
}
if args.mode == 'train':
    del archives['val.tar']
elif args.mode == 'evaluate':
    del archives['cc3m_subset_100k.tar.gz']
missing = [str(root / 'archives' / name) for name in archives if not (root / 'archives' / name).is_file()]
if missing:
    sys.exit('Run python download_data.py or upload these archives:\n' + '\n'.join(missing))
if args.check_archives:
    from download_data import SOURCES
    for name in archives:
        source = root / 'archives' / name
        if source.stat().st_size != SOURCES[name][1]:
            sys.exit('Unexpected archive size: ' + str(source))
    print('Required archives are available with expected sizes.')
    sys.exit(0)
markers = data_root / '.extracted'
markers.mkdir(parents=True, exist_ok=True)
for filename, dest in archives.items():
    # Annotations stay on shared storage; serialize extraction across jobs.
    marker = (root / '.annotations.done') if filename == 'clip_train.tar.gz' else markers / (filename + '.done')
    with (root / '.prepare_data.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            print('Already extracted:', filename, flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print('Extracting:', filename, 'to', dest, flush=True)
        subprocess.run(['tar', 'xf', str(root / 'archives' / filename), '-C', str(dest)], check=True)
        marker.touch()
paths = [root / 'clip_train/cc3m_train_subset.json', root / 'clip_train/coco_val.json', data_root / 'mscoco_val/mscoco_val2014_subset_5k']
if args.mode != 'evaluate':
    paths.append(data_root / 'cc3m_subset_100k')
if args.mode != 'train':
    paths.append(data_root / 'imagenet/val')
for path in paths:
    if not path.exists():
        sys.exit('Expected extracted path does not exist: ' + str(path))
for annotation, image_root in [('coco_val.json', data_root / 'mscoco_val/mscoco_val2014_subset_5k')] + ([] if args.mode == 'evaluate' else [('cc3m_train_subset.json', data_root / 'cc3m_subset_100k')]):
    entries = json.loads((root / 'clip_train' / annotation).read_text())
    missing = [entry['image'] for entry in entries if not (image_root / entry['image']).is_file()]
    if missing:
        sys.exit(f'{len(missing)} missing images for {annotation}: {missing[:5]}')
    print(f'Validated {len(entries)} image paths for {annotation}', flush=True)
if args.mode != 'train':
    classes = [p for p in (data_root / 'imagenet/val').iterdir() if p.is_dir()]
    if len(classes) != 1000:
        sys.exit(f'ImageNet ImageFolder needs 1000 class directories; found {len(classes)}. Inspect archive layout.')
print('Dataset extraction and path validation complete.', flush=True)
