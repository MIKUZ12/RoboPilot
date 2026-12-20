import sys,os
def adapter():
    sys.path.append(os.environ['DP'])
    from XPolicyLab.policy.OpenWAM.model import Model
    from openwam.dataloader.robodojo_contract import arx_x5_calibration
    from openwam.dataloader.transforms.multiview import format_prompt_for_inference
    from openwam.dataloader.utils import poses
    # Only the official model's observation + action conversion methods are needed.
    api=Model.__new__(Model)
    api.default_instruction=''
    api._poses=poses
    api._calibration=arx_x5_calibration()
    api._format_prompt=format_prompt_for_inference
    return api
