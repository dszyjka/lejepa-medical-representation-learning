#!/usr/bin/env bash

usage() {
    echo "usage: $script_dir scan_names_dir split"
}

if [ $# -ne 2 ]; then
    usage >&2
    exit 1
elif [[ $2 != "train" ]] && [[ $2 != "test" ]]; then
    usage >&2
    exit 1
fi

set -e

file=$1
split=$2

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)"
output_dir="${script_dir}/../ct-rate"

mkdir -p "$output_dir"

output_seg_out_dir="${output_dir}/seg"
images_out_dir="${output_dir}/images"

mkdir -p "$images_out_dir" "$output_seg_out_dir"

dataset="ibrahimhamamci/CT-RATE"    

while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" ]] && continue

    IFS='_' read -r -a parts <<< "$line"

    if (( ${#parts[@]} < 3 )); then
        echo "Invalid scan name: $line" >&2
        exit 1
    fi

    folder="${parts[0]}_${parts[1]}"
    scan_folder="${folder}_${parts[2]}"

    subfolder="dataset/${split}/${folder}/${scan_folder}/"
    subfolder_ts="dataset/ts_seg/ts_total/train_fixed/${folder}/${scan_folder}/"

    echo start downloading
    if ! hf download "$dataset" "$subfolder" \
        --repo-type dataset \
        --local-dir "$images_out_dir"; then

        echo "Failed to download images: $line" >&2
        exit 1
    fi

    if ! hf download "$dataset" "$subfolder_ts" \
        --repo-type dataset \
        --local-dir "$output_seg_out_dir"; then

        echo "Failed to download segmentation: $line" >&2
        exit 1
    fi

done < "$file"


echo "Download completed successfully."
