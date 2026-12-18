"""Optional simulation command slew; freeze requests bypass the ramp to zero."""
import numpy as np


def install_slew_limit(raw,max_delta):
    if not 0<max_delta<=1.:raise ValueError('max delta must be in (0,1]')
    if getattr(raw,'_slew_limit_installed',False):raise ValueError('slew limit already installed')
    previous=np.zeros((raw.num_envs,3),dtype=np.float32)
    original_step=raw.step;original_reset=raw._reset_env
    def step(actions,**kwargs):
        if hasattr(actions,'detach'):actions=actions.detach().cpu().numpy()
        requested=np.asarray(actions,dtype=np.float32)
        if requested.shape!=previous.shape or not np.isfinite(requested).all():
            raise ValueError('finite Nx3 actions required')
        limited=previous+np.clip(np.clip(requested,-1,1)-previous,-max_delta,max_delta)
        active=np.asarray(kwargs.get('active_mask',np.ones(raw.num_envs)),dtype=bool)
        limited[~active]=0.;previous[:]=limited
        return original_step(limited,**kwargs)
    def reset(index):
        previous[index]=0.
        return original_reset(index)
    raw.step=step;raw._reset_env=reset;raw._slew_limit_installed=True
