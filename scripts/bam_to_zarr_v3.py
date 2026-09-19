"""BAM (PacBio HiFi with kinetics tags) to a zarr uint8 CSR store, every read in native (as-sequenced) orientation.

Sibling of scripts/bam_to_zarr.py (2026-09-19, docs/indexing_bug_v3.md defect B): same command line, arrays,
chunking and attrs, plus root.attrs['orientation'] = 'native'. Two differences:
  - an aligned BAM stores SEQ reverse-complemented (and QUAL reversed) for reads mapped to the reverse strand,
    while the PacBio per-base tags stay in native orientation (aligners do not orient them). The old script took
    SEQ as stored, so for reverse-mapped reads the sequence sat next to the kinetics of the other end of the
    read. This script takes get_forward_sequence() and get_forward_qualities(), which restore the native
    orientation for reverse-mapped reads and return SEQ and QUAL unchanged for forward-mapped and unaligned reads.
  - secondary and supplementary records are skipped, so a molecule enters the store once.
Reads with a kinetics tag missing, empty (one strand filtered out) or of another length are dropped, as before.

    python -m scripts.bam_to_zarr_v3 --input_path <bam> --output_path <zarr> --config configs/data.yaml --n_reads 0
"""
import os
import pysam
import argparse
import sys
import zarr
import numpy as np
from smrt_foundation.utils import parse_yaml

from numcodecs import blosc
blosc.set_nthreads(6)


def _process_read(read, tags):
    """
    Processes a single pysam.AlignmentRead: one primary record, its tags, and its sequence and
    qualities in native (as-sequenced) orientation. Returns None to skip the record.
    """
    if read.is_secondary or read.is_supplementary:
        return None
    if not all(read.has_tag(tag) for tag in set(tags)-{'seq', 'qual'}):
        return None
    read_data = {}
    for tag in set(tags) - {'seq', 'qual'}:
        tag_data = read.get_tag(tag) if read.has_tag(tag) else None
        read_data[tag] = tag_data
    # native orientation for every read: an aligned BAM stores SEQ and QUAL reverse-complemented and
    # reversed for reverse-mapped reads, the per-base tags stay native (PacBio BAM spec, aligner contract)
    seq, qual = read.get_forward_sequence(), read.get_forward_qualities()
    if seq is None or qual is None:
        return None
    read_data |= {
        'seq': seq,
        'qual': np.asarray(qual, dtype=np.uint8)
    }
    
    # return None if any tags are missing
    if any(read_data[tag] is None or len(read_data[tag]) == 0 for tag in tags):
        return None
    # return None if the sequence is not consistent length across tags
    if len(set([len(v) for k, v in read_data.items()])) != 1:
        return None
    # return a dictionary with data from the read
    return {
        "name": read.query_name,
        "data": read_data,
        "seq_len": read.query_length
    }

def _check_tags(bam_path, tags, n_reads=100, threshold=0.8):
    """
    Checks the first n_check reads. 
    Raises ValueError if ANY requested tag is missing in > threshold % of reads.
    """
    if not tags:
        return

    tag_counts = {t: 0 for t in tags}
    reads_checked = 0

    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for i, read in enumerate(bam):
            if i >= n_reads:
                break
            reads_checked += 1
            for t in tags:
                if read.has_tag(t):
                    tag_counts[t] += 1
    
    if reads_checked == 0:
        raise ValueError("BAM file appears empty.")

    # value error if any of the tags don't meet the threshold
    for t, count in tag_counts.items():
        missing_rate = 1.0 - (count / reads_checked)
        if missing_rate > threshold:
             raise ValueError(
                 f"Tag '{t}' is missing in {missing_rate:.1%} of the first {reads_checked} reads. "
                 f"Threshold is {threshold:.0%}. Aborting."
             )
    
    print(f"Validation successful: All requested tags present in >{1-threshold:.0%} of checked reads.")

def bam_to_zarr(bam_path: str, zarr_path: str, n_reads: int, optional_tags: list, config: dict):
    seq_map = config['data']['token_map']
    fixed_tags = ['seq','qual'] + sorted(list(config['data']['kinetics_features']))
    variable_tags = sorted([t for t in optional_tags if t not in fixed_tags])
    out_columns = fixed_tags+variable_tags
    n = len(out_columns) 
    tag_to_idx = {tag: i for i, tag in enumerate(out_columns)}
    _check_tags(bam_path=bam_path, tags=set(out_columns)-{'seq','qual'}, n_reads=20) # check that the requested tags exist -> exit if they don't

    def _generate_array(tag, read_data):
        """
        Helper function to convert a python list to a np array
        """
        if tag == 'seq':
            return lookup_table[np.frombuffer(read_data[tag].upper().encode('ascii'), dtype=np.uint8)]
        else:
            return np.array(read_data[tag], dtype=np.uint8)
        
    # transfer to numpy byte array
    lookup_table = np.zeros(128, dtype=np.uint8)
    for base, val in seq_map.items():
        if len(base) == 1:
            lookup_table[ord(base)] = val
    
    counters = { "reads_processed": 0, "reads_skipped": 0, }

    #initialize zarr object
    root = zarr.create_group(store=zarr_path)
    root.attrs['features'] = out_columns
    root.attrs['tag_to_idx'] = tag_to_idx
    root.attrs['orientation'] = 'native'  # every read as sequenced; the old bam_to_zarr wrote no such attr
    shard_size_bases = 400_000_000 # unit: bases
    chunk_size_bases = 40_000_000 #20_000_000 -> fast for write
    # initialize the arrays
    z_data = root.create_array(name = 'data', shape=(0, n), chunks=(chunk_size_bases, n), shards=(shard_size_bases, n), dtype='uint8', overwrite=True)
    z_indptr = root.create_array(name = 'indptr', shape=(1,), chunks=(shard_size_bases,), dtype='uint64', overwrite=True)
    # z_data = root.create_array(name = 'data', shape=(0, n), chunks=(shard_size_bases, n), dtype='uint8', overwrite=True)
    z_indptr[0] = 0 # initialize the start of the index pointers
    total_len=0
    # Batching info. This is important for zarr write performance. Writes should be larger than a shard
    # batch_size_reads = shard_size_bases/2_000 # Largely empirical. Note that the unit of this is reads... which conservatively are 10-20k bases 
    batch_size_reads = shard_size_bases/2_000
    batch_data = []
    batch_indptr = []
    batch_i_bases = 0
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False, threads=5) as bam:
        for i, read in enumerate(bam):
            if i >= n_reads and n_reads != 0:
                break
            
            read_dict = _process_read(read, tags=out_columns)
            
            if read_dict is None:
                counters["reads_skipped"] += 1
                continue
            counters["reads_processed"] += 1
                        
            read_len = read_dict['seq_len']
            batch_i_bases += read_len
            total_len += read_len

            read_array = np.stack(([_generate_array(tag, read_dict['data']) for tag, idx in tag_to_idx.items()]), axis=1)
            batch_data.append(read_array)
            batch_indptr.append(total_len)

            if batch_i_bases  >= shard_size_bases:
                stacked_batch = np.concatenate(batch_data, axis=0, dtype='uint8')
                z_data.append(stacked_batch, axis=0)
                z_indptr.append(np.array(batch_indptr, dtype='uint64'))
                batch_data = []
                batch_indptr = []
                batch_i_bases = 0
        if batch_data:
            stacked_batch = np.concatenate(batch_data, axis=0, dtype='uint8')
            z_data.append(stacked_batch, axis=0)
            z_indptr.append(np.array(batch_indptr, dtype='uint64'))
    

    print("--- Debugging Counters ---")
    for key, value in counters.items():
        print(f"{key:<25}: {value}")
    print("--------------------------")

    if counters["reads_processed"] == 0:
        print("no valid reads were found.")

def main():
    parser = argparse.ArgumentParser(
        description="Processes the first N reads or 0 for all of the  dataset." \
        "Outputs a zarr file"
    )
    parser.add_argument('--input_path',
                    type=str,
                    required=True,
                    help="Path to the input BAM file.")
    
    parser.add_argument('--n_reads',
                        type=int,
                        required=True,
                        help="Number of reads to process. 0 for all reads.")
    parser.add_argument('--optional_tags',
                        type=str,
                        nargs='*', 
                        default=[],
                        help='Space-separated list of optional tags to extract (e.g., np sm sx).')
    parser.add_argument('--output_path',
                        type=str,
                        required=True,
                        help="path for output file")
    parser.add_argument('--config',
                        type=str,
                        required=True,
                        help='Path the config file for model configuration')
    args = parser.parse_args()
    if args.n_reads < 0:
        print("Error: n_reads should be positive or 0 (to indicate all reads).")
        sys.exit(1)
    
    config = parse_yaml(args.config)
    
    bam_to_zarr(bam_path=os.path.expanduser(args.input_path),
                zarr_path = args.output_path,
                n_reads=args.n_reads, 
                optional_tags=args.optional_tags,
                config=config)


if __name__ == "__main__":
    main()
