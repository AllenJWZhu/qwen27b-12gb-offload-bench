#!/usr/bin/env python3
"""Print GGUF metadata relevant to offloading and the on-disk size of every block.

Usage: python gguf_inspect.py model.gguf [--ngl N]
Standard library only. Sizes are computed from tensor data offsets, i.e. the
bytes actually read per decoded token for each tensor group.
"""
import struct, sys, os, collections

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) >= 2 else 1)
    path = sys.argv[1]
    ngl = int(sys.argv[sys.argv.index('--ngl') + 1]) if '--ngl' in sys.argv else None
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
        def rstr():
            n = rd('Q'); return f.read(n).decode('utf-8', 'replace')
        assert f.read(4) == b'GGUF', 'not a GGUF file'
        version = rd('I'); n_tensors = rd('Q'); n_kv = rd('Q')
        scalar = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        def value(t):
            if t == 8: return rstr()
            if t == 9:
                et = rd('I'); n = rd('Q'); v = [value(et) for _ in range(n)]
                return v if n <= 16 else f'<array of {n}>'
            return rd(scalar[t])
        kv = {}
        for _ in range(n_kv):
            k = rstr(); kv[k] = value(rd('I'))
        tensors = []
        for _ in range(n_tensors):
            name = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ttype = rd('I'); off = rd('Q')
            tensors.append((off, name, dims, ttype))
        align = kv.get('general.alignment', 32)
        data_start = (f.tell() + align - 1) // align * align
    tensors.sort()
    groups = collections.OrderedDict()
    block_tensors = collections.defaultdict(list)
    for i, (off, name, dims, ttype) in enumerate(tensors):
        end = tensors[i + 1][0] if i + 1 < len(tensors) else size - data_start
        if name.startswith('blk.'):
            key = int(name.split('.')[1])
            block_tensors[key].append(name)
        else:
            key = name
        groups[key] = groups.get(key, 0) + (end - off)
    mtp_blocks = {b for b, names in block_tensors.items() if all('.nextn.' in n for n in names)}
    arch = kv.get('general.architecture')
    print(f'file: {path}\nversion: {version}  tensors: {n_tensors}  arch: {arch}  name: {kv.get("general.name")}')
    for k, v in kv.items():
        if k.startswith(f'{arch}.') and not isinstance(v, list):
            print(f'  {k} = {v}')
    blocks = sorted(k for k in groups if isinstance(k, int))
    others = [k for k in groups if not isinstance(k, int)]
    print('\nnon-block tensors:')
    for k in others: print(f'  {k:28s} {groups[k]/1e9:8.3f} GB')
    print(f'\nblocks: {len(blocks)}  total {sum(groups[b] for b in blocks)/1e9:.3f} GB')
    for b in blocks:
        tag = '  (MTP/nextn)' if b in mtp_blocks else ''
        print(f'  blk.{b:<3d} {groups[b]/1e9:7.3f} GB{tag}')
    if ngl is not None:
        nb = len(blocks); cpu = [b for b in blocks if b < nb - ngl]; gpu = [b for b in blocks if b >= nb - ngl]
        gpu_mtp = [b for b in gpu if b in mtp_blocks]
        gpu_dec = [b for b in gpu if b not in mtp_blocks]
        print(f'\nwith -ngl {ngl} (llama.cpp offloads the LAST N blocks out of {nb}):')
        print(f'  CPU blocks {cpu[0] if cpu else "-"}..{cpu[-1] if cpu else "-"} ({len(cpu)}): {sum(groups[b] for b in cpu)/1e9:.3f} GB')
        if gpu_mtp:
            print(f'  GPU decoder blocks {gpu_dec[0] if gpu_dec else "-"}..{gpu_dec[-1] if gpu_dec else "-"} ({len(gpu_dec)}): {sum(groups[b] for b in gpu_dec)/1e9:.3f} GB')
            print(f'  GPU MTP/nextn blocks {gpu_mtp[0]}..{gpu_mtp[-1]} ({len(gpu_mtp)}): {sum(groups[b] for b in gpu_mtp)/1e9:.3f} GB (ignored when speculation is off)')
        else:
            print(f'  GPU blocks {gpu[0] if gpu else "-"}..{gpu[-1] if gpu else "-"} ({len(gpu)}): {sum(groups[b] for b in gpu)/1e9:.3f} GB')
        print('  note: output.weight stays on CPU unless all blocks are offloaded (or forced with -ot)')

if __name__ == '__main__':
    main()
