"""Download the four archives linked by iSogCLR/README.md (Python stdlib only).

Run on a login/transfer node, or load WebProxy in a compute allocation.
Transfers over an hour belong on grace-dtn1.hprc.tamu.edu or grace-dtn2.
"""
import argparse
import fcntl
import os
from pathlib import Path
import time
import urllib.request

SOURCES = {
    'clip_train.tar.gz': ('142xxRoMaHxX3BIfCw_1b_G_dgu-02Yq3', 4061323),
    'cc3m_subset_100k.tar.gz': ('142zQjlOw0Xw4tKzXMrQjYE6NtGRTeasT', 3065314291),
    'mscoco_val.tar.gz': ('142tMsnclHTTPpnTXHSeNgTUlBk4She6o', 818528257),
    'val.tar': ('1NXhfhwFy-nhdABACkodgYqm9pomDKE39', 6745180160),
}
ROOT = Path(__file__).resolve().parent


def download(name, directory):
    file_id, expected = SOURCES[name]
    target = directory / name
    partial = directory / (name + '.part')
    if target.is_file():
        if target.stat().st_size != expected:
            raise RuntimeError(f'{target} has an unexpected size; inspect it before replacing it')
        print('Already downloaded:', target, flush=True)
        return
    url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
    for attempt in range(1, 4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > expected:
                raise RuntimeError(f'{partial} is larger than the source archive')
            if offset < expected:
                request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(request, timeout=120) as response:
                    append = offset > 0 and response.status == 206
                    if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise RuntimeError('Unexpected Content-Range response')
                    first = response.read(512)
                    if 'text/html' in response.headers.get('Content-Type', '') or b'<!doctype' in first.lower() or b'<html' in first.lower():
                        raise RuntimeError('Drive returned a permission/quota page; use your backup or retry later')
                    print(f'Downloading {name} ({"resuming" if append else "starting"})', flush=True)
                    total = offset if append else 0
                    last_report = time.monotonic()
                    with partial.open('ab' if append else 'wb') as output:
                        output.write(first)
                        total += len(first)
                        while chunk := response.read(1024 * 1024):
                            output.write(chunk)
                            total += len(chunk)
                            if time.monotonic() - last_report >= 30:
                                print(f'  {name}: {total / expected:.1%}', flush=True)
                                last_report = time.monotonic()
                        output.flush()
                        os.fsync(output.fileno())
            if partial.stat().st_size != expected:
                raise RuntimeError(f'Incomplete {name}: {partial.stat().st_size} / {expected} bytes')
            partial.replace(target)
            print('Downloaded:', target, flush=True)
            return
        except Exception as exc:
            print(f'{name}, attempt {attempt}: {exc}', flush=True)
            if attempt == 3:
                raise
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'archives')
    parser.add_argument('--only', choices=list(SOURCES), nargs='+')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for filename in args.only or SOURCES:
            download(filename, args.directory)
