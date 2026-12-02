"""Development extension of D: mixed sampling and current-residual history.

The calibration and periodic chord metric are project extensions, not claims
of verbatim reproduction of the original D paper. Legacy D is unchanged.
"""
import math
import torch
from policies import (DPolicy, uniform_points, residual_scores, clipped_probabilities,
                      transfer_history, _weighted_draw, _charge)


def mixed_probabilities(scores, clip_ratio, uniform_mix):
    if not math.isfinite(uniform_mix) or not 0 <= uniform_mix <= 1:
        raise ValueError('uniform_mix must be in [0,1]')
    q, reason = clipped_probabilities(scores, clip_ratio)
    return (1-uniform_mix)*q + uniform_mix/len(q), reason


def history_coordinates(points, engine, metric):
    if metric == 'raw':
        return points
    if metric != 'normalized_periodic':
        raise ValueError('Unknown history distance metric')
    t = (points[:,0]-engine.t_min)/(engine.t_max-engine.t_min)
    phase = 2*math.pi*(points[:,1]-engine.x_min)/(engine.x_max-engine.x_min)
    return torch.stack((t, torch.cos(phase)/(2*math.pi), torch.sin(phase)/(2*math.pi)),1)


def calibrated_history(raw_residual, weight, step, beta_c, eps):
    r2 = raw_residual.to(weight).square()
    correction = -math.expm1(step*math.log(beta_c)) if step else 0.
    m4 = correction*r2.square()
    return dict(weights=weight.detach().clone(), m4=m4,
                irdr=r2/(r2+eps),
                last_seen=torch.full_like(weight,step,dtype=torch.long))


class RevisedDPolicy(DPolicy):
    def __init__(self, engine):
        super().__init__('d_local', engine)
        self.warmup = self.config.get('warmup_updates',1000)
        self.freeze_fraction = float(self.config.get('freeze_fraction',.75))
        self.uniform_mix = float(self.config.get('uniform_mix',.5))
        self.history_mode = self.config.get('history_mode','residual_calibrated')
        self.metric = self.config.get('metric','normalized_periodic')
        self.score_causal = self.config.get('score_causal',False)
        self.sampling_mode = self.config.get('sampling_mode','residual')
        if isinstance(self.warmup,bool) or not isinstance(self.warmup,int) or self.warmup < 0:
            raise ValueError('Invalid D warmup updates')
        if not math.isfinite(self.freeze_fraction) or not 0 < self.freeze_fraction <= 1:
            raise ValueError('Invalid D freeze fraction')
        if not math.isfinite(self.uniform_mix) or not 0 <= self.uniform_mix <= 1:
            raise ValueError('Invalid uniform mixture')
        if self.history_mode not in ('residual_calibrated','legacy_idw','reset'):
            raise ValueError('Unknown history mode')
        if self.metric not in ('normalized_periodic','raw') or self.sampling_mode not in ('uniform','residual'):
            raise ValueError('Unknown metric/sampling mode')
        if not isinstance(self.score_causal,bool):
            raise ValueError('score_causal must be boolean')
        self.stats.update(history_transfer=self.history_mode, history_metric=self.metric,
                          uniform_mix=self.uniform_mix, warmup_updates=self.warmup,
                          freeze_fraction=self.freeze_fraction, revision=engine.cfg['refinement']['revision'])

    def before_step(self, engine):
        self._ensure(engine)
        step = int(engine.model_step)
        if (step <= 0 or step < self.warmup or step >= math.ceil(engine.max_updates*self.freeze_fraction)
                or step % self.interval or self.last_refresh == step):
            return
        plans=[]
        reasons=[]
        for j,(lo,hi) in enumerate(zip(engine.windows[:-1],engine.windows[1:])):
            mask=(engine.point_bank[:,0]>=lo)&((engine.point_bank[:,0]<=hi) if j==len(engine.windows)-2
                                             else (engine.point_bank[:,0]<hi))
            old_ids=torch.where(mask)[0]
            n=len(old_ids)
            replace=int(math.floor(n*self.fraction))
            if replace<1:
                raise ValueError('D replacement cannot be empty in a declared stratum')
            count=max(replace,int(math.ceil(n*self.multiplier)))
            candidates=uniform_points(engine,count,lo,hi)
            # Calibration also needs actual residuals in the uniform ablation.
            raw=residual_scores(engine,candidates,self.config.get('scan_chunk',512))
            score=raw.clone()
            if self.score_causal:
                bins=((candidates[:,0]-engine.t_min)/(engine.t_max-engine.t_min)*len(engine.global_causal)).long()
                weights=engine.global_causal[bins.clamp(0,len(engine.global_causal)-1)].detach().cpu().double()
                score*=weights.sqrt()
            if self.sampling_mode=='uniform':
                q=torch.full((count,),1/count,dtype=torch.float64)
                reason=None
            else:
                q,reason=mixed_probabilities(score,self.clip_ratio,self.uniform_mix)
            selected=_weighted_draw(q,replace,engine.policy_generator)
            new=candidates[selected.to(engine.device)]
            drop=old_ids[torch.randperm(n,generator=engine.policy_generator)[:replace].to(engine.device)]
            current_step=int(self.state.step)
            if self.history_mode=='reset':
                weight=torch.ones_like(self.state.weights['res'][drop])
                transferred=dict(weights=weight,m4=torch.zeros_like(weight),irdr=torch.zeros_like(weight),
                                 last_seen=torch.full_like(drop,current_step))
            else:
                fields=('weights','m4','irdr','last_seen') if self.history_mode=='legacy_idw' else ('weights',)
                transferred=transfer_history(history_coordinates(engine.point_bank[old_ids],engine,self.metric),
                    history_coordinates(new,engine,self.metric),
                    {key:getattr(self.state,key)['res'][old_ids] for key in fields},
                    current_step=current_step,neighbours=self.neighbours,
                    chunk=self.config.get('idw_chunk',64),deadline=engine.check_deadline)
                if self.history_mode=='residual_calibrated':
                    transferred=calibrated_history(raw[selected],transferred['weights'],current_step,self.beta_c,self.eps)
                _charge(engine,'history_interpolated_points',replace)
            if any(not bool(torch.isfinite(value).all()) for value in transferred.values()):
                raise FloatingPointError('Nonfinite new-point history')
            if reason:
                reasons.append(dict(step=step,reason=reason,stratum=j))
            plans.append((drop,new,transferred))
        # No optimizer update observes a half-committed refresh.
        engine.check_deadline()
        for drop,new,transferred in plans:
            engine.replace_points(drop,new)
            collections={}
            for key,value in transferred.items():
                collection=dict(getattr(self.state,key))
                collection['res']=collection['res'].clone()
                collection['res'][drop]=value
                collections[key]=collection
            self.state=self.state._replace(**collections)
        self.last_refresh=step
        self.stats['refresh_count']+=1
        self.stats['last_refresh_step']=step
        self.stats['last_replaced_points']=sum(len(row[0]) for row in plans)
        self.stats['degenerate_distribution_events'].extend(reasons)

