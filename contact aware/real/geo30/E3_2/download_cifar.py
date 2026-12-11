#!/usr/bin/env python3
"""Verify CIFAR100 integrity; download/repair only if requested."""
import argparse
from pathlib import Path
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity, download_and_extract_archive

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    a=parser.parse_args()
    p=Path(__file__).resolve().parents[2]/'data'
    folder=p/CIFAR100.base_folder
    files=CIFAR100.train_list+CIFAR100.test_list+[(CIFAR100.meta['filename'],CIFAR100.meta['md5'])]
    if not all(check_integrity(str(folder/name),md5) for name,md5 in files):
        if a.check:
            print('CIFAR-100 missing or invalid at',p)
            return 1
        # Re-extract the verified archive even when only the metadata is corrupt.
        download_and_extract_archive(CIFAR100.url,str(p),filename=CIFAR100.filename,md5=CIFAR100.tgz_md5)
        if not all(check_integrity(str(folder/name),md5) for name,md5 in files):
            raise RuntimeError('CIFAR-100 integrity verification failed after download')
    print('CIFAR-100 ready at',p)
    return 0
if __name__=='__main__':raise SystemExit(main())
