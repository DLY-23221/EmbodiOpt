"""Unpack pinned jammy amd64 packages privately. No root / apt changes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import platform

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build/glim99'
URLS = {'koide3': ['https://koide3.github.io/ppa/ubuntu2204/'],
        'ubuntu': ['https://archive.ubuntu.com/ubuntu/', 'https://mirrors.tuna.tsinghua.edu.cn/ubuntu/',
                   'https://mirrors.aliyun.com/ubuntu/']}

def valid(path, checksum):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest() == checksum

def fetch(item):
    dest = BUILD/'apt'/Path(item['path']).name
    if valid(dest, item['sha256']):
        return dest
    part = dest.with_suffix('.part')
    for base in URLS[item['source']]:
        cmd = ['curl', '-fsSL', '--proto', '=https', '--max-time', '90', '--retry', '1',
               '-o', str(part), base+item['path']]
        if not subprocess.run(cmd).returncode and valid(part, item['sha256']):
            part.replace(dest)
            print('Verified',dest.name,flush=True)
            return dest
    raise RuntimeError('Download or SHA256 failed for '+dest.name)

def install():
    if platform.machine()!='x86_64' or 'VERSION_ID="22.04"' not in Path('/etc/os-release').read_text():
        raise SystemExit('Requires Ubuntu 22.04 amd64')
    (BUILD/'apt').mkdir(parents=True,exist_ok=True)
    lock = json.loads(Path(__file__).with_name('glim99.lock.json').read_text())
    with ThreadPoolExecutor(max_workers=5) as pool:
        archives=list(pool.map(fetch, lock.values()))
    for deb in archives:
        subprocess.run(['dpkg-deb','-x',deb,BUILD/'root'],check=True)

if __name__=='__main__':
    install()
    root=BUILD/'root'
    ros=root/'opt/ros/humble'
    libs=[ros/'lib',root/'usr/local/lib',root/'usr/lib/x86_64-linux-gnu']
    includes=[ros/'include/glim',root/'usr/local/include',root/'usr/include',root/'usr/include/opencv4',
              Path('/usr/include/eigen3')]
    subprocess.run(['g++','-std=c++17','-O2','-DNDEBUG','-DGLIM_USE_OPENCV',
                    *['-I'+str(x) for x in includes],*['-L'+str(x) for x in libs],
                    '-Wl,-rpath-link,'+':'.join(map(str,libs)),ROOT/'src/as2_agent/mapping/glim99.cpp',
                    '-lglim','-lgtsam_points','-lgtsam','-loctomap','-loctomath',
                    '-o',BUILD/'glim99'],check=True)
