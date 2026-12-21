"""Read nvcc -Xptxas=-v stderr for the sm_70 Q6_K_R benchmark."""
import csv
import re
import sys


def read(lines):
    results = {}
    key = None
    for line in lines:
        if "Compiling entry function" in line:
            key = None
            if "for 'sm_70'" not in line:
                continue
            match = re.search(r'q6r_qb8_kernelILi(\d+)EE|q6r_kernelILi(\d+)ELi1ELb0ELb1EE', line)
            if match:
                key = (int(match[1] or match[2]), 'qb8' if match[1] else 'planes')
                spills = None
        elif key is not None and 'bytes spill stores' in line:
            spills = [int(x) for x in re.findall(r'(\d+) bytes (?:stack frame|spill stores|spill loads)', line)]
        elif key is not None and (match := re.search(r'Used (\d+) registers', line)):
            if not spills or len(spills) != 3 or key in results:
                raise ValueError(f'Incomplete or duplicate resource record for {key}')
            results[key] = (int(match[1]), *spills)
            key = None
    return results


if __name__ == '__main__':
    rows = read(sys.stdin)
    if set(rows) != {(b, k) for b in range(1, 17) for k in ('planes', 'qb8')}:
        sys.exit('Expected both sm_70 kernels for every B from 1 to 16')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['B', 'kernel', 'registers', 'stack_B', 'spill_store_B', 'spill_load_B'])
    for key, counts in sorted(rows.items()):
        out.writerow([*key, *counts])
