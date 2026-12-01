NCHUNKS={{ nchunks }}
IDX={{ chunk_index }}
# Chunks split the target conformers into contiguous, work-balanced ranges
# (--target-chunk), so each chunk reads only its own part of the fragment library.
# Non-load-bearing tuning knobs (uncomment to override; they never change the result):
grow_opts=(
#  --nprocs 8              # default: the CPU allocation (SLURM_CPUS_PER_TASK)
#  --cache-size 100000000  # pose cache, in total over the --nprocs workers
#  --trace-block-mb 2
)
{{ python }} {{ alaric_dir }}/grow.py \
  --source-poses {{ input_result_path }} \
  --source-sequence {{ source_sequence }} \
  --target-sequence {{ target_sequence }} \
  --direction {{ direction }} \
  --crmsd {{ crmsd }} \
  --ov-rmsd {{ ovrmsd }} \
  --output {{ output_path }} \
  {{ restrict_args }} \
  {{ conformer_args }} \
  {{ exclude_args }} \
  --bucket-size 16 \
  --target-chunk "$IDX" "$NCHUNKS" \
  --unorganized-subdirs \
  ${grow_opts[@]+"${grow_opts[@]}"}
### ORGANIZE ###
{{ organize_command }}
