"""Plain networks and Adam with explicitly declared author learning-rate rules."""
import math
import torch
from torch import nn


class PlainMLP(nn.Module):
    def __init__(self, hidden_dim=64, depth=4):
        super().__init__()
        layers = []
        for a, b in zip([2] + [hidden_dim] * (depth - 1), [hidden_dim] * depth):
            linear = nn.Linear(a, b)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.Tanh()]
        linear = nn.Linear(hidden_dim, 1)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        self.layers = nn.Sequential(*layers, linear)

    def forward(self, inputs):
        return self.layers(inputs)


class PlainAdam:
    def __init__(self, parameters, config):
        self.parameters = list(parameters)
        self.config = dict(config, schedule_free=False, gradient_clip=False)
        self.initial_lr = float(config.get('learning_rate', 1e-3))
        self.lr_schedule = config.get('lr_schedule', 'constant')
        self.decay_rate = float(config.get('decay_rate', config.get('delta', 1.)))
        self.decay_steps = float(config.get('decay_steps', 1.))
        self.decay_staircase = bool(config.get('decay_staircase', False))
        if self.lr_schedule not in ('constant', 'exponential'):
            raise ValueError('Adam lr_schedule must be constant or exponential')
        if (not math.isfinite(self.initial_lr) or self.initial_lr < 0
                or not math.isfinite(self.decay_rate) or self.decay_rate <= 0
                or not math.isfinite(self.decay_steps) or self.decay_steps <= 0):
            raise ValueError('Invalid Adam learning-rate schedule')
        self.base = torch.optim.Adam(self.parameters, lr=self.initial_lr,
                                     betas=tuple(config.get('betas', (config.get('beta1', .9), config.get('beta2', .999)))),
                                     eps=config.get('eps', 1e-8))
        self.step_index = 0
        self.last_lr = self.current_lr
        self.last_clip_applied = False
        self.last_grad_norm = 0.
        self.last_update_norm = 0.

    @property
    def current_lr(self):
        if self.lr_schedule == 'exponential':
            exponent = self.step_index / self.decay_steps
            if self.decay_staircase:
                exponent = math.floor(exponent)
            return self.initial_lr * self.decay_rate ** exponent
        return self.base.param_groups[0]['lr']

    def zero_grad(self):
        self.base.zero_grad(set_to_none=True)

    def step(self):
        gradients = [p.grad for p in self.parameters if p.grad is not None]
        norm = torch.sqrt(sum(g.detach().square().sum() for g in gradients))
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError('Nonfinite gradient in plain Adam')
        self.last_grad_norm = float(norm)
        self.last_lr = self.current_lr
        if self.lr_schedule == 'exponential':
            for group in self.base.param_groups:
                group['lr'] = self.last_lr
        self.base.step()
        self.step_index += 1

    def state_dict(self):
        return {'base': self.base.state_dict(), 'step_index': self.step_index,
                'last_grad_norm': self.last_grad_norm, 'last_lr': self.last_lr,
                'config': dict(self.config), 'format_version': 2}

    def load_state_dict(self, state):
        if 'config' in state and state['config'] != self.config:
            raise ValueError('Adam checkpoint configuration differs')
        self.base.load_state_dict(state['base'])
        self.step_index = int(state['step_index'])
        self.last_grad_norm = float(state['last_grad_norm'])
        self.last_lr = float(state.get('last_lr', self.base.param_groups[0]['lr']))
