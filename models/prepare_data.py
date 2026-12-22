"""Bước 1 của mọi thực nghiệm: đọc các bộ dữ liệu trong data/ và dựng đầu vào cho mọi model vào processed/.

    python prepare_data.py                       # mọi bộ trong data/
    python prepare_data.py --data Yelp-PA        # chỉ một bộ

Mỗi bộ được dựng độc lập, hai lần: từ train (giai đoạn 1) và từ train + val (giai đoạn 2). Bộ nào không đổi thì bỏ qua.
Không ghi gì vào data/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Graph'))
import common  # noqa: E402


def outdated(name, fit_on):
    mark = common.OUT_ROOT / (name + ('_trainval' if fit_on == 'trainval' else '')) / 'nguon.txt'
    return not mark.is_file() or mark.read_text() != common.fingerprint(common.DATA / name)


def main():
    names = common.datasets()
    p = argparse.ArgumentParser(description='Dựng đầu vào cho mọi model')
    p.add_argument('--data', nargs='+', choices=names, default=names, metavar='BỘ', help='Mặc định là mọi bộ: ' + ', '.join(names))
    p.add_argument('--force', action='store_true', help='Dựng lại cả khi dữ liệu không đổi')
    a = p.parse_args()
    start, jobs = time.time(), []
    for name in a.data:
        for fit_on in ('train', 'trainval'):
            if a.force or outdated(name, fit_on):
                cmd = [sys.executable, '-W', 'ignore', '-X', 'utf8', str(HERE / 'Graph' / 'build_all.py'), '--data_name', name, '--fit_on', fit_on]
                jobs.append((name, fit_on, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8')))
            else:
                print('{} ({}): đã có, dữ liệu không đổi'.format(name, fit_on))
    failed = False
    for name, fit_on, job in jobs:
        out = job.communicate()[0]
        print('\n===== {} ({}) ====='.format(name, fit_on))
        print(out.split('\nChạy GUGEN')[0].rstrip())
        failed |= job.returncode != 0
    if failed:
        sys.exit('\nCó bộ dựng bị LỖI, xem thông báo ở trên')
    print('\nXong sau {:.0f} giây'.format(time.time() - start))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
