#!/bin/bash
set -eo pipefail
export RP_TASK="$1" H20_OUT="$OUT/$TAG/$1" EVAL_NUM=1 ROBODOJO_GPT_VISUAL=0
unset PYTHONPATH PYTHONHOME http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
if [[ ${RP_NATIVE:-0} == 1 ]];then
    suite=$P/experiments/steer-s1-robodojo-terra-csKRn3tc
    export ROBODOJO_PATH=$D STEER_DOJO_RUNTIME_ROOT=$H20_OUT ROBODOJO_DRIVER_MODE=container
    export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0
    export PATH="$suite/bin:$PATH" IMAGEIO_FFMPEG_EXE="$suite/bin/ffmpeg"
    export ROBODOJO_RUNTIME_DEPS="$suite/client-deps" ROBODOJO_RENDER_INTERMEDIATE=1
    export PYTHONPATH="$P/code/Steer-S1:$D:$D/XPolicyLab"
    cp "$suite/simulator_env.sh" "$H20_OUT/"
    ln -sfn "$suite/gl-libraries" "$H20_OUT/gl-libraries"
    cd "$D"
    ulimit -c 0
    exec bash "$suite/isaac_client.sh" -u "$R/robopilot/dojo_sim.py" --task_name "$1" --env_cfg_type arx_x5 --num_envs 1 --device_id 0 --policy_name OpenWAM --port 19872 --host 127.0.0.1 --protocol ws --policy_server_url ws://127.0.0.1:19872 --additional_info "$TAG" --seed 0 --headless --enable_cameras --kit_args "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/log/file=$H20_OUT/kit.log"
fi
source "$B/setup.sh"
cd "$ROBODOJO_PATH"
source "$B/simulator_env.sh"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/compat:$LD_LIBRARY_PATH"
export CUDA_VISIBLE_DEVICES=0
opts="$ROBODOJO_KIT_ARGS --ext-folder $suite/kit-exts --/app/extensions/registryEnabled=false --/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false --/app/window/disableUi=true --/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true --/log/file=$H20_OUT/kit.log"
exec "$project/envs/robodojo-isaac51-check/bin/python" -u "$R/robopilot/dojo_sim.py" --task_name "$1" --env_cfg_type arx_x5 --num_envs 1 --device_id 0 --policy_name OpenWAM --port 19872 --host 127.0.0.1 --protocol ws --policy_server_url ws://127.0.0.1:19872 --additional_info "$TAG" --seed 0 --headless --enable_cameras --kit_args "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera $opts" --experience "$ROBODOJO_PATH/third_party/IsaacLab/apps/isaaclab.python.headless.kit"
