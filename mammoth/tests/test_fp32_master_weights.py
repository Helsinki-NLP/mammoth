"""fp32 master weights for bf16/fp16 training.

The model is built in bf16 (model_dtype), but the optimizer must update an fp32 copy of each
low-precision parameter and copy it back. Without it, Adam updates smaller than half a bf16 step
round away: an RMSNorm gain initialised at 1.0 (bf16 neighbours 0.996 / 1.0078) never moves at
lr=3e-4, and weight decay is a no-op.
"""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mammoth.model_builder import validate_optimizer_coverage
from mammoth.utils.optimizers import MultipleOptimizer, get_base_optimizer

LR = 3e-4


def _opts(optim='adamw', max_grad_norm=1.0, model_dtype='bf16'):
    return SimpleNamespace(
        optim=optim, learning_rate=LR, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.01,
        max_grad_norm=max_grad_norm, decay_method='none', start_decay_steps=None,
        model_dtype=model_dtype, train_from=None,
    )


class _Component:
    """Duck-typed DistributedComponent: one named submodule of the model."""

    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name

    def named_parameters(self, model):
        return model[self.name].named_parameters()


class _TQM:
    def __init__(self, names):
        self.components = [_Component(n) for n in names]

    def get_my_distributed_components(self):
        return self.components


def _model(dtype, seed=0):
    torch.manual_seed(seed)
    return nn.ModuleDict({
        'norm': nn.RMSNorm(16, eps=1e-6),
        'lin': nn.Linear(16, 16, bias=False),
    }).to(dtype)


def _optim(model, **kw):
    opts = _opts(**kw)
    subs = MultipleOptimizer._get_suboptimizers(model, _TQM(list(model.keys())), get_base_optimizer(opts), opts)
    return MultipleOptimizer(subs)


def _train_step(model, optim, seed):
    g = torch.Generator().manual_seed(seed)
    dtype = model['lin'].weight.dtype
    x = torch.randn(8, 16, generator=g).to(dtype)
    optim.zero_grad()
    loss = (model['lin'](model['norm'](x)) - x).float().pow(2).mean()
    optim.backward(loss)
    optim.externally_managed_step([SimpleNamespace(component=c) for c in _TQM(list(model.keys())).components])


def _run(model, optim, steps, start=0):
    for s in range(start, start + steps):
        _train_step(model, optim, seed=s)


def test_bf16_norm_gain_is_trained():
    """The bug: at lr=3e-4 a bf16 gain of 1.0 never moves without an fp32 master copy."""
    model = _model(torch.bfloat16)
    _run(model, _optim(model), steps=50)
    assert (model['norm'].weight != 1.0).any()


def test_bf16_tracks_fp32_training():
    """Accumulated in fp32, bf16 training follows fp32 training instead of losing ~60% of updates."""
    ref, low = _model(torch.float32), _model(torch.bfloat16)
    low.load_state_dict({k: v.to(torch.bfloat16) for k, v in ref.state_dict().items()})
    ref.load_state_dict({k: v.float() for k, v in low.state_dict().items()})  # same start point
    ref_opt, low_opt = _optim(ref, model_dtype='fp32'), _optim(low)
    _run(ref, ref_opt, steps=100)
    _run(low, low_opt, steps=100)
    drift_ref = (ref['norm'].weight - 1.0).abs().mean()
    err = (low['norm'].weight.float() - ref['norm'].weight).abs().mean()
    assert drift_ref > 0.01
    assert err < 0.2 * drift_ref


def test_model_param_is_rounded_master_and_state_is_fp32():
    model = _model(torch.bfloat16)
    optim = _optim(model)
    _run(model, optim, steps=3)
    for name, sub in optim.suboptimizers.items():
        for group in sub.param_groups:
            for master in group['params']:
                assert master.dtype == torch.float32
                state = sub._optimizer.state[master]
                assert state['exp_avg'].dtype == torch.float32
                assert state['exp_avg_sq'].dtype == torch.float32
        for model_p, master in zip(model[name].parameters(), sub.param_groups[0]['params']):
            assert model_p.dtype == torch.bfloat16
            assert torch.equal(model_p, master.to(torch.bfloat16))


def test_fp32_model_has_no_master_copy():
    """fp32 training is unchanged: the optimizer works on the model parameters themselves."""
    model = _model(torch.float32)
    optim = _optim(model, model_dtype='fp32')
    for name, sub in optim.suboptimizers.items():
        assert sub.param_groups[0]['params'][0] is next(model[name].parameters())


def test_model_grads_are_zeroed():
    """zero_grad must clear the model's grads, not just the master grads, or they accumulate."""
    model = _model(torch.bfloat16)
    optim = _optim(model)
    _run(model, optim, steps=1)
    optim.zero_grad()
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())


def test_untrained_component_is_not_stepped():
    model = _model(torch.bfloat16)
    optim = _optim(model)
    before = model['lin'].weight.clone()
    optim.zero_grad()
    optim.backward(model['norm'](torch.randn(4, 16).to(torch.bfloat16)).float().sum())
    optim.externally_managed_step([SimpleNamespace(component=_Component('norm'))])
    assert torch.equal(model['lin'].weight, before)


def test_weights_loaded_after_optimizer_creation_are_kept():
    """train_single builds the optimizer *before* loading checkpoint weights into the model.

    The master copy must be taken from the loaded weights, not from the init weights the model
    had at construction time; otherwise the first step silently reverts the checkpoint.
    """
    model = _model(torch.bfloat16)
    optim = _optim(model)
    loaded = _model(torch.bfloat16, seed=1)
    model.load_state_dict(loaded.state_dict())
    _run(model, optim, steps=1)
    diff = (model['lin'].weight.float() - loaded['lin'].weight.float()).abs().max()
    assert diff < 10 * LR


def test_resume_restores_master_exactly():
    """Saving and restoring the optimizer keeps the fp32 master (sub-bf16 progress included):
    a resumed run continues exactly like an uninterrupted one."""
    straight = _model(torch.bfloat16)
    straight_opt = _optim(straight)
    _run(straight, straight_opt, steps=6)

    first = _model(torch.bfloat16)
    first_opt = _optim(first)
    _run(first, first_opt, steps=3)
    model_state = {k: v.clone() for k, v in first.state_dict().items()}
    optim_state = {k: sub.state_dict() for k, sub in first_opt.suboptimizers.items()}

    resumed = _model(torch.bfloat16, seed=1)
    resumed_opt = _optim(resumed)                  # built before the checkpoint is loaded
    resumed.load_state_dict(model_state)
    for k, sub in resumed_opt.suboptimizers.items():
        sub.load_state_dict(optim_state[k])
    _run(resumed, resumed_opt, steps=3, start=3)

    for k in straight.state_dict():
        assert torch.equal(resumed.state_dict()[k], straight.state_dict()[k]), k


def test_resume_from_checkpoint_without_master():
    """Checkpoints written before this change hold bf16 Adam state and no master copy: the
    state is upcast to fp32 and the master is taken from the loaded model weights."""
    old = _model(torch.bfloat16)
    old_opt = {
        name: torch.optim.AdamW(old[name].parameters(), lr=LR) for name in old
    }
    for name in old:
        old[name].weight.grad = torch.ones_like(old[name].weight)
        old_opt[name].step()
    old_state = {
        name: {'training_step': 2, 'decay_step': 2, 'optimizer': o.state_dict()}
        for name, o in old_opt.items()
    }

    model = _model(torch.bfloat16, seed=1)
    optim = _optim(model)
    model.load_state_dict(old.state_dict())
    for name, sub in optim.suboptimizers.items():
        sub.load_state_dict(old_state[name])
        master = sub.param_groups[0]['params'][0]
        assert sub._optimizer.state[master]['exp_avg'].dtype == torch.float32
    _run(model, optim, steps=1)
    diff = (model['lin'].weight.float() - old['lin'].weight.float()).abs().max()
    assert diff < 10 * LR


def test_validate_optimizer_coverage_with_master_weights():
    model = _model(torch.bfloat16)
    optim = _optim(model)
    validate_optimizer_coverage(model, optim)

    del optim.suboptimizers['norm']
    with pytest.raises(Exception, match='norm.weight'):
        validate_optimizer_coverage(model, optim)


def test_fp16_with_grad_scaler():
    """fp16 + GradScaler: grads are unscaled on the fp32 masters, then clipped and stepped."""
    ref, low = _model(torch.float32), _model(torch.float16)
    ref.load_state_dict({k: v.float() for k, v in low.state_dict().items()})
    ref_opt = _optim(ref, model_dtype='fp32')
    low_opt = _optim(low, model_dtype='fp16')
    scaler = torch.amp.GradScaler('cpu', init_scale=1024.0)
    low_opt.grad_scaler = scaler
    for sub in low_opt.suboptimizers.values():
        sub.grad_scaler = scaler
    _run(ref, ref_opt, steps=20)
    _run(low, low_opt, steps=20)
    assert (low['norm'].weight != 1.0).any()
    err = (low['norm'].weight.float() - ref['norm'].weight).abs().max()
    assert err < 0.2 * (ref['norm'].weight - 1.0).abs().max()
