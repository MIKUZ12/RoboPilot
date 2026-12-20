#!/usr/bin/env bash
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
driver_libs="$run/nvidia-${ROBODOJO_DRIVER_MODE:-native}"
mkdir -p -m 700 "$driver_libs" "$run/xdg"
for stem in libcuda libEGL_nvidia libnvidia-ptxjitcompiler libnvidia-nvvm; do
    if [[ "${ROBODOJO_DRIVER_MODE:-native}" == container && "$stem" != libEGL_nvidia ]]; then
        continue
    fi
    name="$stem.so.$driver"
    file=$(ldconfig -p | awk -v name="$name" '$1 == name && !found { print $NF; found=1 }')
    if [[ -z "$file" ]]; then
        for directory in /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/local/nvidia/lib64 /usr/local/lib64 /usr/lib64; do
            if [[ -r "$directory/$name" ]]; then file="$directory/$name"; break; fi
        done
    fi
    if [[ -z "$file" ]]; then
        if [[ "$stem" == libcuda || "$stem" == libEGL_nvidia ]]; then
            echo "Native NVIDIA driver library missing: $name" >&2
            return 1
        fi
        continue
    fi
    soname=1
    if [[ "$stem" == libEGL_nvidia ]]; then soname=0; fi
    if [[ "$stem" == libnvidia-nvvm ]]; then soname=4; fi
    ln -sfn "$(readlink -f "$file")" "$driver_libs/$stem.so.$soname"
    printf '%s -> %s\n' "$stem.so.$soname" "$(readlink -f "$file")"
done
printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3.242"}}' > "$driver_libs/vulkan.json"
printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$driver_libs/egl.json"
export LD_LIBRARY_PATH="$driver_libs:$run/gl-libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$driver_libs/vulkan.json" VK_ICD_FILENAMES="$driver_libs/vulkan.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$driver_libs/egl.json"
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES XDG_RUNTIME_DIR="$run/xdg"
export ROBODOJO_KIT_ARGS="--/rtx/verifyDriverVersion/enabled=false --/ngx/enabled=false --/rtx-transient/resourcemanager/enableTextureStreaming=false --/crashreporter/enabled=false"
if [[ ${ROBODOJO_DRIVER_MODE:-native} == native ]]; then unset CUDA_VISIBLE_DEVICES; fi
