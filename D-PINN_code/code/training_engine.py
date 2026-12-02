"""PDE-independent training, non-refundable branch costs, and full continuation."""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from ab_controller import ABController, ABConfig
from model import PirateNet, build_model
from plain_components import PlainMLP
from optimizer import create_optimizer
from suite_config import config_hash

KEYS=('res','ics','bc_left','bc_right')

class BudgetExhausted(RuntimeError): pass

def tree_copy(x,device='cpu'):
    if torch.is_tensor(x): return x.detach().to(device).clone()
    if isinstance(x,dict): return {k:tree_copy(v,device) for k,v in x.items()}
    if isinstance(x,tuple) and hasattr(x,'_fields'): return type(x)(*(tree_copy(v,device) for v in x))
    if isinstance(x,tuple): return tuple(tree_copy(v,device) for v in x)
    if isinstance(x,list): return [tree_copy(v,device) for v in x]
    return deepcopy(x)

def sub_seed(seed,tag):
    return int.from_bytes(hashlib.sha256(f'{seed}:{tag}'.encode()).digest()[:8],'little')%(2**63-1)

def atomic_json(path,value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def atomic_checkpoint(path,value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp'); torch.save(value,tmp); tmp.replace(path)

def append_json(path,value):
    with Path(path).open('a',encoding='utf-8') as out:
        out.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')

class Engine:
    def __init__(self,cfg,device='cpu',seed=None):
        from pde_problems import get_problem
        self.cfg=deepcopy(cfg); self.config=self.cfg
        if config_hash(cfg)!=cfg['config_id']: raise ValueError('Configuration hash mismatch')
        # Multi-branch high-order graphs can accumulate float32 gradients in
        # different orders across reconstructed CUDA models. SOAP can amplify
        # those low bits in nearly degenerate preconditioner eigenspaces.
        torch.autograd.set_multithreading_enabled(cfg['autograd_multithreading'])
        if seed is not None and seed!=cfg['seed']: raise ValueError('Seed differs from configuration')
        self.seed=cfg['seed']; self.device=torch.device(device)
        self.dtype={'float32':torch.float32,'float64':torch.float64}[cfg.get('dtype','float32')]
        self.is_paper=cfg['method'].startswith('paper_')
        self.recipe_state=dict(phase_index=0,phase_updates=0,phase_active=False,
            finished=False,terminal_reason=None,history=[])
        self.stop_callback=None
        if self.device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no silent fallback')
        self.problem=get_problem(cfg['pde']); self.profile=cfg['profile']
        for key in ('t_min','t_max','x_min','x_max'): setattr(self,key,float(getattr(self.problem,key)))
        self.windows=np.linspace(self.t_min,self.t_max,cfg['window_count']+1).tolist()
        self.batch_size=cfg['batch_size']; self.block_steps=cfg['block_steps']; self.max_updates=cfg['max_updates']
        self.pool_per_window=cfg['pool_size']//cfg['window_count']
        self.model_step=0; self.deadline=math.inf; self.cost=defaultdict(int); self._in_step=False
        for key in ('paid_updates','proposal_updates','calibration_updates','committed_updates',
                    'theta_optimizer_steps','model_backwards','validation_backwards','monitor_evals','residual_points','candidate_points',
                    'condition_points','snapshot_captures','snapshot_restores'): self.cost[key]=0
        self.generator=torch.Generator().manual_seed(sub_seed(self.seed,'batch'))
        self.policy_generator=torch.Generator().manual_seed(sub_seed(self.seed,'policy:'+cfg['method']))
        bank_rng=torch.Generator().manual_seed(sub_seed(self.seed,'initial-bank'))
        self.point_bank=(self.initial_points(cfg['pool_size'],bank_rng) if self.is_paper else
            torch.cat([self.uniform_points(self.pool_per_window,bank_rng,lo,hi)
                       for lo,hi in zip(self.windows[:-1],self.windows[1:])])).to(self.device)
        self.point_ids=torch.arange(len(self.point_bank),device=self.device); self.next_point_id=len(self.point_bank)
        self.cost['cumulative_unique_points']=self.next_point_id
        self.panels={}
        for name,nr,nc in (('train',0,cfg['condition_points']),
                ('control',cfg['control_points'],cfg['control_condition_points']),
                ('audit',cfg['audit_points'],cfg['audit_condition_points'])):
            gen=torch.Generator().manual_seed(sub_seed(self.seed,'panel:'+name))
            # Strictly positive paired BC times; AC's initial corner is not C1-periodic.
            nb=cfg.get('boundary_points',nc) if name=='train' else nc
            times=(torch.arange(nb,dtype=self.dtype)+.5)/max(1,nb)*(self.t_max-self.t_min)+self.t_min
            if name=='train' and cfg.get('bc_sampling')=='random':
                times=self.t_min+(self.t_max-self.t_min)*torch.rand(nb,generator=gen,dtype=self.dtype)
                times=times.clamp_min(torch.finfo(self.dtype).eps)
            if name=='train' and cfg.get('condition_grid') and nc:
                grid_size=int(cfg.get('condition_grid_size',max(512,nc)))
                if nc>grid_size: raise ValueError('Initial-condition sample exceeds its declared grid')
                if cfg.get('condition_grid_endpoint',False):
                    grid=torch.linspace(self.x_min,self.x_max,grid_size,dtype=self.dtype)
                else:
                    grid=torch.linspace(self.x_min,self.x_max,grid_size+1,dtype=self.dtype)[:-1]
                x=grid[torch.randperm(grid_size,generator=gen)[:nc]]
            else:
                x=self.x_min+(self.x_max-self.x_min)*torch.rand(nc,generator=gen,dtype=self.dtype)
            ic=torch.stack((torch.full_like(x,self.t_min),x),1).to(self.device)
            self.panels[name]={'res':self.uniform_points(nr,gen).to(self.device), 'ics':ic,
                'times':times.to(self.device),'u0':self.problem.initial(x.to(self.device)).detach()}
        train=self.panels['train']; self.ics_points=train['ics']; self.u0=train['u0']
        self.bc_left_points=torch.stack((train['times'],torch.full_like(train['times'],self.x_min)),1)
        self.bc_right_points=torch.stack((train['times'],torch.full_like(train['times'],self.x_max)),1)
        self.condition_ids={'ics':torch.arange(len(self.ics_points),device=self.device),
            'bc_left':torch.arange(len(train['times']),device=self.device),
            'bc_right':torch.arange(len(train['times']),device=self.device)}
        self.monitor_points=self.panels['control']['res']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(sub_seed(self.seed,'model'))
            previous_dtype=torch.get_default_dtype()
            try:
                torch.set_default_dtype(self.dtype)
                self.model=build_model(cfg,self.problem).to(device=self.device,dtype=self.dtype)
            finally:
                torch.set_default_dtype(previous_dtype)
        self.pi_initialization=None
        if cfg['model']['pi_init']: self.physics_initialization()
        self.optimizer_config=self._phase_optimizer_config(0) if self.is_paper else deepcopy(cfg['optimizer'])
        self.optimizer=create_optimizer(self.model,self.optimizer_config); self.parameters=list(self.model.parameters())
        self.component_weights={k:1. for k in KEYS}
        self.global_causal=torch.ones(cfg['causal_bins'],device=self.device,dtype=self.dtype)
        self.causal_block=-1; self.monitor_step=-1; self.metrics={}
        self.policy=None
        self.initial_parameter_hash=self.parameter_hash(); self._initial_data_hash=self.initial_data_hash()
        from policies import make_policy
        self.policy=make_policy(cfg['method'],self)
        self.controller=None
        if cfg['method'] in ('ab','enhanced_ab','a_only'):
            opts={k:v for k,v in cfg['ab'].items() if k!='warmup_steps'}
            if cfg['method']=='a_only': opts['calibration_fraction']=0.
            self.controller=ABController(ABConfig(**opts))
        self.b_state={'decisions':0,'candidate':0,'calibrations':0,'last_allocation':None}
        self.cumulative_training_seconds=0.; self.cumulative_evaluation_seconds=0.; self.log_sequence=0
        self.evaluated_milestones=[]; self._update_monitor()

    def uniform_points(self,n,generator=None,lo=None,hi=None):
        gen=self.policy_generator if generator is None else generator
        z=torch.rand(int(n),2,generator=gen,dtype=self.dtype)
        z[:,0]=(self.t_min if lo is None else lo)+z[:,0]*((self.t_max if hi is None else hi)-(self.t_min if lo is None else lo))
        z[:,1]=self.x_min+z[:,1]*(self.x_max-self.x_min)
        return z

    def initial_points(self,n,generator):
        """Author sampling design with an independent, checkpointed seed stream."""
        design=self.cfg.get('sampling_design','uniform')
        if design in ('uniform','pseudo'):
            return self.uniform_points(n,generator)
        seed=int(torch.randint(0,2**31-1,(1,),generator=generator).item())
        if design in ('lhs','latin_hypercube'):
            from scipy.stats import qmc
            z=qmc.LatinHypercube(d=2,seed=seed).random(n)
        elif design=='hammersley':
            # Deterministic base-two Hammersley, excluding the all-zero corner.
            indices=np.arange(1,n+1,dtype=np.int64); work=indices.copy()
            radical=np.zeros(n); factor=.5
            while np.any(work):
                radical+=factor*(work%2); work//=2; factor*=.5
            z=np.column_stack((indices/(n+1),radical))
        else:
            raise ValueError('Unknown recipe sampling design: '+str(design))
        if self.cfg.get('sampling_fold_time',False):
            # SA-PINN authors sample [-1, 1] in time, then fold with abs().
            z[:,0]=np.abs(2*z[:,0]-1)
        z[:,0]=self.t_min+z[:,0]*(self.t_max-self.t_min)
        z[:,1]=self.x_min+z[:,1]*(self.x_max-self.x_min)
        return torch.as_tensor(z,dtype=self.dtype)

    @torch.no_grad()
    def physics_initialization(self):
        # Only prescribed analytic IC; repeat as an initialization prior, never future labels.
        xs=torch.linspace(self.x_min,self.x_max,256,device=self.device)
        ts=torch.linspace(self.t_min,self.t_max,8,device=self.device)
        tt,xx=torch.meshgrid(ts,xs,indexing='ij'); pts=torch.stack((tt.flatten(),xx.flatten()),1)
        features=torch.cat([self.model.features(p).cpu() for p in pts.split(512)])
        targets=self.problem.initial(xs).cpu().repeat(len(ts)).double().reshape(-1,1)
        cutoff=torch.finfo(features.dtype).eps*max(features.shape)
        sol=torch.linalg.lstsq(features.double(),targets,rcond=cutoff,driver='gelsd')
        self.model.set_pi_init(sol.solution.float().to(self.device))
        self.pi_initialization={'rank':int(sol.rank),'known_initial_condition_only':True}

    def parameter_hash(self):
        h=hashlib.sha256()
        for k,v in self.model.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def initial_data_hash(self):
        h=hashlib.sha256(); h.update(self.point_bank.detach().cpu().numpy().tobytes())
        for p in self.panels.values():
            for v in p.values(): h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def can_spend(self,steps):
        return isinstance(steps,int) and steps>=0 and self.cost['paid_updates']+steps<=self.max_updates and time.perf_counter()<self.deadline

    def check_deadline(self):
        if time.perf_counter()>=self.deadline: raise BudgetExhausted('Short-benchmark time limit reached')

    def charge_candidate_points(self,n): self.cost['candidate_points']+=int(n)
    def charge_validation_backward(self): self.cost['validation_backwards']+=1

    def residual(self,points,create_graph=True):
        self.cost['residual_points']+=len(points)
        r,coords=self.problem.residual(self.model,points,create_graph=create_graph)
        return r

    def boundary_squared(self,times):
        self.cost['condition_points']+=2*len(times)
        if self.problem.boundary_kind!='dirichlet': self.cost['boundary_derivative_points']+=2*len(times)
        return self.problem.boundary_squared(self.model,times)

    def _raw_squared(self,points,panel='train'):
        p=self.panels[panel]
        self.cost['residual_points']+=len(points)
        r,coords=self.problem.residual(self.model,points,create_graph=True)
        ic=((self.model(p['ics']).flatten()-p['u0']).square() if len(p['ics']) else
            torch.empty(0,device=self.device,dtype=self.dtype))
        self.cost['condition_points']+=len(ic)
        bc=self.boundary_squared(p['times'])
        self.last_residual,self.last_coords=r,coords
        return {'res':r.square(),'ics':ic,**bc}

    def loss_coefficient(self,key): return self.cfg['loss_coefficients'][key]*self.component_weights[key]

    def objective_raw(self,raw,points):
        result=dict(raw)
        if self.cfg['causal']:
            bins=((points[:,0]-self.t_min)/(self.t_max-self.t_min)*len(self.global_causal)).long().clamp(0,len(self.global_causal)-1)
            result['res']=raw['res']*self.global_causal[bins]
        return result

    def base_loss(self,raw,points=None):
        vals=raw if points is None else self.objective_raw(raw,points)
        return sum(self.loss_coefficient(k)*vals[k].mean() for k in KEYS
                   if vals[k].numel() and self.loss_coefficient(k)!=0)

    def monitor_objective(self):
        self.cost['monitor_evals']+=1
        raw=self._raw_squared(self.panels['control']['res'],'control')
        if self.cfg.get('recipe_protocol'):
            return sum(v.mean() for v in raw.values())
        return sum(self.cfg['loss_coefficients'][k]*v.mean() for k,v in raw.items())

    def _physics_metrics(self,panel):
        self.cost['monitor_evals']+=1; p=self.panels[panel]
        raw=self._raw_squared(p['res'],panel)
        values={k:float(v.detach().mean()) for k,v in raw.items()}
        if not all(math.isfinite(v) for v in values.values()): raise FloatingPointError('Nonfinite physics monitor')
        return values,raw['res'].detach()

    def _update_monitor(self):
        values,r2=self._physics_metrics('control')
        recipe_score=sum(self.cfg['loss_coefficients'][k]*v for k,v in values.items())
        self.metrics={**values,'score':sum(values.values()) if self.cfg.get('recipe_protocol') else recipe_score,
            'recipe_weighted_score':recipe_score}
        self.monitor_step=self.model_step
        self._control_residuals=r2

    def _update_causal(self):
        if not self.cfg['causal']: return
        n=self.cfg['causal_bins']; times=self.panels['control']['res'][:,0]
        bins=((times-self.t_min)/(self.t_max-self.t_min)*n).long().clamp(0,n-1)
        means=torch.zeros(n,device=self.device); counts=torch.zeros(n,device=self.device)
        means.scatter_add_(0,bins,self._control_residuals); counts.scatter_add_(0,bins,torch.ones_like(times))
        means=means/counts.clamp_min(1)
        self.global_causal=torch.exp(-self.cfg['causal_tolerance']*(means.cumsum(0)-means)).detach()

    def sample_default(self,action='joint',allocation=None):
        if self.cfg.get('full_batch',False):
            if action!='joint' or allocation is not None:
                raise ValueError('Author full-batch recipes do not accept window quotas')
            ids=torch.arange(len(self.point_bank),device=self.device)
            return self.point_bank,{'res':ids,**self.condition_ids}
        perm=torch.randperm(len(self.point_bank),generator=self.generator).to(self.device)
        regions=((self.point_bank[:,0]-self.t_min)/(self.t_max-self.t_min)*3).long().clamp(0,2)
        if action!='joint':
            i=('W1','W2','W3').index(action); ids=perm[regions[perm]==i][:self.batch_size]
        elif allocation is None: ids=perm[:self.batch_size]
        else:
            a=np.asarray(allocation,dtype=float)
            if a.shape!=(3,) or not np.isfinite(a).all() or (a<0).any() or not np.isclose(a.sum(),1): raise ValueError('Invalid allocation')
            target=a*self.batch_size; counts=np.floor(target).astype(int)
            for i in np.argsort(-(target-counts),kind='stable')[:self.batch_size-int(counts.sum())]: counts[i]+=1
            parts=[perm[regions[perm]==i][:int(n)] for i,n in enumerate(counts) if n]
            ids=torch.cat(parts)
        if len(ids)!=self.batch_size: raise ValueError('Point bank cannot satisfy fixed batch/window quota')
        return self.point_bank[ids],{'res':ids,**self.condition_ids}

    def replace_points(self,indices,newcoords):
        ids=torch.as_tensor(indices,device=self.device,dtype=torch.long)
        p=torch.as_tensor(newcoords,device=self.device,dtype=self.point_bank.dtype)
        if p.shape!=(len(ids),2) or len(ids.unique())!=len(ids) or not torch.isfinite(p).all(): raise ValueError('Invalid replacement')
        self.point_bank[ids]=p; self.point_ids[ids]=torch.arange(self.next_point_id,self.next_point_id+len(ids),device=self.device)
        self.next_point_id+=len(ids); self.cost['cumulative_unique_points']=self.next_point_id

    def append_points(self,newcoords):
        p=torch.as_tensor(newcoords,device=self.device,dtype=self.point_bank.dtype)
        if p.ndim!=2 or p.shape[1]!=2 or not torch.isfinite(p).all(): raise ValueError('Invalid additional points')
        old=len(self.point_bank); self.point_bank=torch.cat((self.point_bank,p))
        self.point_ids=torch.cat((self.point_ids,torch.arange(self.next_point_id,self.next_point_id+len(p),device=self.device)))
        self.next_point_id+=len(p); self.cost['cumulative_unique_points']=self.next_point_id
        return torch.arange(old,len(self.point_bank),device=self.device)

    def _gradnorm(self):
        # E7 declared common enhancement: unweighted/ungated independent physical components.
        raw=self._raw_squared(self.panels['control']['res'],'control')
        vals=(raw['res'].mean(),raw['ics'].mean(),raw['bc_left'].mean()+raw['bc_right'].mean())
        norms=[]
        for i,value in enumerate(vals):
            grads=torch.autograd.grad(value,self.parameters,retain_graph=i<2,allow_unused=True)
            norms.append(torch.sqrt(sum(g.detach().square().sum() for g in grads if g is not None)))
        ns=torch.stack(norms); self.cost['validation_backwards']+=3
        if not torch.isfinite(ns).all(): raise FloatingPointError('Nonfinite GradNorm')
        avg=ns.mean()
        if float(avg)==0: return
        weights=(avg/(ns+1e-5*avg)).cpu().tolist()
        for key,value in zip(KEYS,(weights[0],weights[1],weights[2],weights[2])):
            self.component_weights[key]=.9*self.component_weights[key]+.1*value

    def _train_step(self,action,allocation):
        if self.policy is not None and hasattr(self.policy,'before_step'): self.policy.before_step(self)
        if self.policy is not None and hasattr(self.policy,'sample'):
            points,ids=self.policy.sample(self,action,allocation)
        else: points,ids=self.sample_default(action,allocation)
        self.optimizer.zero_grad(); raw=self._raw_squared(points)
        loss=self.policy.loss(self,raw,points,ids) if self.policy is not None and hasattr(self.policy,'loss') else self.base_loss(raw,points)
        if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite training loss')
        self.cost['model_backwards']+=1; loss.backward()
        if self.policy is not None and hasattr(self.policy,'after_backward'): self.policy.after_backward(self,loss)
        self.optimizer.step()
        self.cost['theta_optimizer_steps']+=1
        if self.policy is not None and hasattr(self.policy,'after_step'): self.policy.after_step(self)
        self.model_step+=1
        if self.cfg['gradnorm'] and (self.model_step-1)%self.cfg['gradnorm_every']==0: self._gradnorm()
        return float(loss.detach())

    def _phase_optimizer_config(self,index):
        phase=self.cfg['phases'][index]
        result={k:deepcopy(v) for k,v in phase.items() if k not in
            ('updates','name','reset_optimizer','refresh_before','optimizer','freeze_policy','cycle')}
        result['kind']=phase['optimizer']
        return result

    def _activate_recipe_phase(self):
        state=self.recipe_state
        if state['finished']:
            return False
        if state['phase_active']:
            return True
        index=state['phase_index']
        if index>=len(self.cfg['phases']):
            state.update(finished=True,terminal_reason='recipe_finished')
            return False
        phase=self.cfg['phases'][index]
        # No checkpoint may claim an exact continuation halfway through a
        # resampling transition or optimizer reset.
        safe=self.capture() if phase.get('refresh_before') else None
        self._in_step=True
        if phase.get('refresh_before'):
            if not hasattr(self.policy,'refresh_for_phase'):
                raise RuntimeError('Recipe requires a phase-boundary sampler')
            try:
                self.policy.refresh_for_phase(self)
            except BudgetExhausted:
                # Cancel only the unfinished state transition; all candidate
                # evaluations already performed remain in the cost ledger.
                self.restore(safe)
                raise
        self.optimizer_config=self._phase_optimizer_config(index)
        if phase.get('reset_optimizer',True) or index==0:
            self.optimizer=create_optimizer(self.model,self.optimizer_config)
        else:
            raise ValueError('A non-reset multi-phase optimizer needs an explicit transition rule')
        state['phase_active']=True
        self._in_step=False
        return True

    def _finish_recipe_phase(self,reason):
        state=self.recipe_state; phase=self.cfg['phases'][state['phase_index']]
        state['history'].append(dict(index=state['phase_index'],
            name=phase.get('name',phase['optimizer']),optimizer=phase['optimizer'],
            requested_updates=int(phase['updates']),actual_updates=int(state['phase_updates']),
            paid_at_end=int(self.cost['paid_updates']),active_points=len(self.point_bank),reason=reason))
        state['phase_index']+=1; state['phase_updates']=0; state['phase_active']=False
        if state['phase_index']>=len(self.cfg['phases']):
            state['finished']=True
            state['terminal_reason']='optimizer_tolerance' if reason=='optimizer_tolerance' else 'recipe_finished'

    def _lbfgs_iteration(self):
        # The complete paper recipes use a finite, fixed full batch during each
        # L-BFGS phase. In particular a closure never changes SA masks or data.
        if not self.cfg.get('full_batch',False):
            raise ValueError('L-BFGS recipe requires a declared fixed full batch')
        points,ids=self.sample_default()
        evaluations=0
        self.cost['lbfgs_calls']+=1
        self._in_step=True
        def closure():
            nonlocal evaluations
            self.optimizer.zero_grad()
            raw=self._raw_squared(points)
            loss=(self.policy.loss_for_lbfgs(self,raw,points,ids)
                  if self.policy is not None else self.base_loss(raw,points))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite fixed-objective L-BFGS closure')
            evaluations+=1
            self.cost['closure_evals']+=1; self.cost['gradient_evals']+=1
            if self.optimizer.evaluation_kind=='accepted_point':
                self.cost['accepted_point_evals']+=1
            elif evaluations>1:
                self.cost['line_search_evals']+=1
            self.cost['model_backwards']+=1
            loss.backward()
            return loss
        try:
            loss=self.optimizer.step(closure)
        except BaseException:
            # An interrupted optimizer attempt is never silently refunded or
            # resumed from possibly modified line-search state.
            self.cost['paid_updates']+=1; self.cost['committed_updates']+=1
            raise
        count=int(self.optimizer.last_inner_iterations)
        self.cost['paid_updates']+=count; self.cost['committed_updates']+=count
        self.cost['theta_optimizer_steps']+=count; self.cost['lbfgs_inner_iterations']+=count
        self.model_step+=count
        self._in_step=False
        return float(loss.detach()),count,self.optimizer.last_stop_reason

    def _advance_recipe(self,steps):
        done=0; last_loss=None; status=None
        while done<steps and self.can_spend(1) and not self.recipe_state['finished']:
            if self.stop_callback is not None and self.stop_callback():
                status='user_pause'; break
            self.check_deadline()
            if not self._activate_recipe_phase(): break
            phase=self.cfg['phases'][self.recipe_state['phase_index']]
            if self.recipe_state['phase_updates']>=int(phase['updates']):
                self._finish_recipe_phase('phase_budget_reached'); continue
            if phase['optimizer']=='lbfgs':
                last_loss,count,stop=self._lbfgs_iteration()
            else:
                self.cost['paid_updates']+=1; self.cost['committed_updates']+=1
                self.cost['gradient_evals']+=1
                self._in_step=True
                last_loss=self._train_step('joint',None)
                self._in_step=False; count=1; stop=None
            done+=count; self.recipe_state['phase_updates']+=count
            if stop:
                self._finish_recipe_phase(stop)
            elif self.recipe_state['phase_updates']>=int(phase['updates']):
                self._finish_recipe_phase('phase_budget_reached')
        self._update_monitor()
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
        return dict(last_loss=last_loss,steps=done,model_step=self.model_step,
            score=self.metrics['score'],phase='committed',action='joint',status=status,
            recipe_phase=deepcopy(self.recipe_state))

    def advance(self,allocation=None,steps=1,phase='committed',action='joint'):
        if phase not in ('proposal','calibration','committed') or not isinstance(steps,int) or steps<1: raise ValueError('Invalid advance')
        if not self.can_spend(steps): raise BudgetExhausted('Paid update budget exhausted')
        if self.is_paper:
            if allocation is not None or action!='joint' or phase!='committed':
                raise ValueError('Paper recipes cannot silently accept project controller updates')
            return self._advance_recipe(steps)
        for _ in range(steps):
            self.check_deadline()
            block=self.model_step//self.block_steps
            if block!=self.causal_block:
                if self.monitor_step!=self.model_step: self._update_monitor()
                self._update_causal(); self.causal_block=block
            self.cost['paid_updates']+=1; self.cost[phase+'_updates']+=1
            self._in_step=True
            loss=self._train_step(action,allocation)
            self._in_step=False
        self._update_monitor()
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
        return {'last_loss':loss,'model_step':self.model_step,'score':self.metrics['score'],
                'phase':phase,'steps':steps,'action':action,'allocation':allocation}

    def capture(self):
        self.cost['snapshot_captures']+=1
        return tree_copy(dict(model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            model_step=self.model_step,point_bank=self.point_bank,point_ids=self.point_ids,next_point_id=self.next_point_id,
            batch_rng=self.generator.get_state(),policy_rng=self.policy_generator.get_state(),
            component_weights=self.component_weights,global_causal=self.global_causal,
            causal_block=self.causal_block,monitor_step=self.monitor_step,metrics=self.metrics,
            control_residuals=self._control_residuals,policy=None if self.policy is None else self.policy.state_dict(),
            recipe_state=deepcopy(self.recipe_state),optimizer_config=deepcopy(self.optimizer_config)))

    def restore(self,state):
        # Counterfactual restore NEVER refunds costs or extends deadlines.
        self.cost['snapshot_restores']+=1
        self.model.load_state_dict(state['model'])
        if self.is_paper:
            self.recipe_state=deepcopy(state['recipe_state'])
            self.optimizer_config=deepcopy(state['optimizer_config'])
            self.optimizer=create_optimizer(self.model,self.optimizer_config)
        self.optimizer.load_state_dict(state['optimizer'])
        for k in ('model_step','next_point_id','causal_block','monitor_step'): setattr(self,k,int(state[k]))
        for k in ('point_bank','point_ids','global_causal'): setattr(self,k,state[k].to(self.device).clone())
        self._control_residuals=state['control_residuals'].to(self.device).clone()
        self.component_weights=deepcopy(state['component_weights']); self.metrics=deepcopy(state['metrics'])
        self.generator.set_state(state['batch_rng'].cpu()); self.policy_generator.set_state(state['policy_rng'].cpu())
        if self.policy is not None: self.policy.load_state_dict(state['policy'])
        elif state['policy'] is not None: raise ValueError('Policy checkpoint mismatch')
        self._in_step=False

    def checkpoint_state(self):
        state=self.capture()
        return dict(schema_version=2 if self.cfg.get('recipe_protocol') else 1,config=self.cfg,config_id=self.cfg['config_id'],state=state,
            resumable=not self._in_step,
            cost=dict(self.cost),controller=None if self.controller is None else self.controller.state_dict(),
            b_state=deepcopy(self.b_state),cumulative_training_seconds=self.cumulative_training_seconds,
            cumulative_evaluation_seconds=self.cumulative_evaluation_seconds,log_sequence=self.log_sequence,
            evaluated_milestones=self.evaluated_milestones,initial_parameter_hash=self.initial_parameter_hash,
            initial_data_hash=self._initial_data_hash)

    def load_checkpoint_state(self,saved):
        expected_schema=2 if self.cfg.get('recipe_protocol') else 1
        if saved.get('schema_version')!=expected_schema or saved.get('config_id')!=self.cfg['config_id']: raise ValueError('Checkpoint configuration differs')
        if not saved.get('resumable',False):
            raise ValueError('Checkpoint was captured inside an unfinished update; exact continuation is unsafe. Preserve this failed attempt and start a separate campaign.')
        self.restore(saved['state']); self.cost=defaultdict(int,saved['cost'])
        if self.controller is not None: self.controller.load_state_dict(saved['controller'])
        self.b_state=deepcopy(saved['b_state'])
        for k in ('cumulative_training_seconds','cumulative_evaluation_seconds','log_sequence'):
            setattr(self,k,saved[k])
        self.evaluated_milestones=list(saved['evaluated_milestones'])
        self.initial_parameter_hash=saved['initial_parameter_hash']; self._initial_data_hash=saved['initial_data_hash']

    def audit_metrics(self):
        metrics,_=self._physics_metrics('audit')
        return metrics

    @torch.no_grad()
    def evaluation(self):
        # The only reference-data access in training_engine. Never called by policies/controllers.
        t,x,truth,metadata=self.problem.load_reference()
        t=np.asarray(t,dtype=np.float64); x=np.asarray(x,dtype=np.float64); truth=np.asarray(truth,dtype=np.float64)
        tt,xx=np.meshgrid(t,x,indexing='ij'); pts=torch.as_tensor(np.stack((tt.ravel(),xx.ravel()),1),device=self.device,dtype=self.dtype)
        pred=torch.cat([self.model(p).flatten().cpu() for p in pts.split(4096)]).numpy().astype(np.float64).reshape(truth.shape)
        if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite test prediction')
        err=pred-truth
        def weights(z,periodic=False):
            if periodic:
                gaps=np.diff(np.r_[z,z[0]+self.x_max-self.x_min]); return (gaps+np.roll(gaps,1))/2
            out=np.empty_like(z); out[0]=(z[1]-z[0])/2; out[-1]=(z[-1]-z[-2])/2; out[1:-1]=(z[2:]-z[:-2])/2; return out
        wx=weights(x,self.problem.boundary_kind!='dirichlet'); wt=weights(t); w=wt[:,None]*wx[None,:]
        def rel(e,u,ww): return float(np.sqrt(np.sum(ww*e*e)/max(np.sum(ww*u*u),1e-30)))
        # Integrate each declared window with its exact time endpoints. The
        # reference grid need not contain 1/3 or 2/3; interpolate the spatial
        # squared-error/solution energy densities for trapezoidal quadrature.
        err_energy=(err*err) @ wx
        truth_energy=(truth*truth) @ wx
        window_l2=[]
        for left,right in zip(self.windows[:-1],self.windows[1:]):
            tw=np.r_[left,t[(t>left)&(t<right)],right]
            numerator=np.trapezoid(np.interp(tw,t,err_energy),tw)
            denominator=np.trapezoid(np.interp(tw,t,truth_energy),tw)
            window_l2.append(float(np.sqrt(numerator/max(denominator,1e-30))))
        metrics=dict(relative_l2=rel(err,truth,w),rmse=float(np.sqrt(np.sum(w*err*err)/w.sum())),
            max_absolute_error=float(abs(err).max()),terminal_relative_l2=rel(err[-1],truth[-1],wx),
            final_time_l2=rel(err[-1],truth[-1],wx),
            window_l2=window_l2,window_bounds=self.windows,
            time_relative_l2=[rel(a,b,wx) for a,b in zip(err,truth)],reference_metadata=metadata,
            evaluation_rule='quadrature-weighted relative L2; final retained model; no test selection')
        return metrics,dict(t=t,x=x,prediction=pred,reference=truth,error=err)

def b_only_step(engine,steps):
    """Declared replacement ablation: fixed cyclic nomination, occasional paired B."""
    s=engine.b_state; opts=engine.cfg['ab']; s['decisions']+=1
    candidate=[.25,.25,.25]; candidate[s['candidate']%3]=.5
    due=s['decisions']%opts['calibration_every']==0
    h=min(opts['calibration_steps'],steps)
    paid=engine.cost['paid_updates']; allowed=engine.cost['calibration_updates']+2*h<=opts['calibration_fraction']*(paid+2*h)+1e-12
    if not due or not allowed or not engine.can_spend(steps+h):
        return engine.advance(allocation=s['last_allocation'],steps=steps)
    root=engine.capture(); safe=root
    try:
        engine.advance(steps=h,phase='calibration'); joint=engine.capture(); safe=joint; score=engine.metrics['score']
        engine.restore(root); engine.advance(allocation=candidate,steps=h,phase='calibration')
        accept=score-engine.metrics['score']>opts['calibration_min_relative_gain']*max(abs(score),1e-30)
        safe=engine.capture() if accept else joint; engine.restore(safe)
        s['last_allocation']=candidate if accept else None; s['candidate']+=1; s['calibrations']+=1
        if steps>h: engine.advance(allocation=s['last_allocation'],steps=steps-h)
        return {'controller':'b_only_fixed_nomination','accepted':accept,'allocation':s['last_allocation']}
    except Exception:
        engine.restore(safe); raise

def run_one_budget(engine,folder,checkpoint_every=1000,stop_requested=None,time_limit=None):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter(); engine.deadline=math.inf if time_limit is None else started+float(time_limit)
    engine.stop_callback=stop_requested
    status='completed'; reason='requested_updates_reached'; next_save=engine.cost['paid_updates']+checkpoint_every
    if engine.device.type=='cuda': torch.cuda.reset_peak_memory_stats(engine.device)
    def save(): atomic_checkpoint(folder/'checkpoint.pt',engine.checkpoint_state())
    try:
        while engine.can_spend(1):
            if engine.is_paper and engine.recipe_state['finished']:
                reason=engine.recipe_state['terminal_reason']; break
            if stop_requested is not None and stop_requested(): status='paused'; reason='user_requested_pause'; break
            before=time.perf_counter(); remaining=engine.max_updates-engine.cost['paid_updates']
            method=engine.cfg['method']
            # A timed stop can occur inside a block; finish that same RR block
            # after continuation instead of extending the selected window.
            block_remaining=(engine.block_steps-engine.model_step%engine.block_steps
                             if method.endswith('round_robin') else engine.block_steps)
            n=min(block_remaining,remaining)
            try:
                if engine.controller is not None and engine.model_step>=engine.cfg['ab']['warmup_steps']:
                    if remaining<4:
                        alloc=(engine.controller.last_record or {}).get('selected_allocation')
                        record=engine.advance(allocation=alloc,steps=remaining)
                    else: record=engine.controller.step(engine,commit_steps=min(engine.block_steps,remaining-3))
                elif method=='b_only' and engine.model_step>=engine.cfg['ab']['warmup_steps']:
                    record=b_only_step(engine,n)
                else:
                    action=('W1','W2','W3')[(engine.model_step//engine.block_steps)%3] if method.endswith('round_robin') else 'joint'
                    record=engine.advance(steps=n,action=action)
            finally:
                if engine.device.type=='cuda': torch.cuda.synchronize(engine.device)
                engine.cumulative_training_seconds+=time.perf_counter()-before
            engine.log_sequence+=1
            append_json(folder/'training.jsonl',dict(sequence=engine.log_sequence,paid_updates=engine.cost['paid_updates'],
                retained_updates=engine.model_step,training_seconds=engine.cumulative_training_seconds,
                cost=dict(engine.cost),physics=dict(engine.metrics),physics_score=engine.metrics['score'],active_points=len(engine.point_bank),decision=record))
            print(f"{engine.cfg['pde']} {method} seed={engine.seed} paid={engine.cost['paid_updates']}/{engine.max_updates} retained={engine.model_step}",flush=True)
            milestones=[v for v in engine.cfg['evaluation_checkpoints'] if v<=engine.cost['paid_updates'] and v not in engine.evaluated_milestones and v<engine.max_updates]
            if milestones:
                evstart=time.perf_counter(); metric,_=engine.evaluation(); engine.cumulative_evaluation_seconds+=time.perf_counter()-evstart
                append_json(folder/'evaluation_curve.jsonl',dict(requested_milestones=milestones,actual_paid_updates=engine.cost['paid_updates'],
                    training_seconds=engine.cumulative_training_seconds,cost=dict(engine.cost),test=metric))
                engine.evaluated_milestones.extend(milestones)
            if engine.cost['paid_updates']>=next_save:
                save(); next_save=engine.cost['paid_updates']+checkpoint_every
            if record.get('status')=='budget_stop': status='paused'; reason='controller_time_limit'; break
            if record.get('status')=='user_pause': status='paused'; reason='user_requested_pause'; break
            if engine.is_paper and engine.recipe_state['finished']:
                reason=engine.recipe_state['terminal_reason']; break
        if engine.cost['paid_updates']<engine.max_updates and status=='completed':
            if engine.is_paper and engine.recipe_state['finished']:
                reason=engine.recipe_state['terminal_reason']
            else:
                status='paused'; reason='short_benchmark_time_limit'
    except BudgetExhausted:
        status='paused'; reason='short_benchmark_time_limit'
    except KeyboardInterrupt:
        status='interrupted'; reason='unsafe_keyboard_interrupt'; raise
    except Exception:
        # Runner records failure; checkpoint is best effort, never reported as completed.
        try: save()
        except Exception: pass
        raise
    save()
    evstart=time.perf_counter(); metrics,fields=engine.evaluation(); audit=engine.audit_metrics()
    engine.cumulative_evaluation_seconds+=time.perf_counter()-evstart
    np.savez_compressed(folder/'fields.npz',**fields)
    valid=all(math.isfinite(metrics[k]) for k in ('relative_l2','rmse','max_absolute_error'))
    satisfied=engine.cost['paid_updates']==engine.max_updates
    terminal_valid=status=='completed' and (satisfied or (engine.is_paper and engine.recipe_state['finished']))
    summary=dict(execution_status=status,budget_satisfied=satisfied,evaluation_valid=valid,
        completed=terminal_valid and valid,protocol_completed=terminal_valid and valid,
        terminal_valid=terminal_valid,stop_reason=reason,config_id=engine.cfg['config_id'],
        pde=engine.cfg['pde'],method=engine.cfg['method'],profile=engine.profile,seed=engine.seed,
        requested_paid_updates=engine.max_updates,cost=dict(engine.cost),retained_updates=engine.model_step,
        unfinished_theta_attempts=engine.cost['paid_updates']-engine.cost['theta_optimizer_steps'],
        resume_safe=not engine._in_step,
        training_seconds=engine.cumulative_training_seconds,evaluation_seconds=engine.cumulative_evaluation_seconds,
        total_seconds=time.perf_counter()-started,initial_parameter_hash=engine.initial_parameter_hash,
        initial_data_hash=engine._initial_data_hash,test=metrics,audit=audit,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(engine.device) if engine.device.type=='cuda' else None,
        policy_diagnostics=engine.policy.diagnostics() if engine.policy is not None and hasattr(engine.policy,'diagnostics') else {},
        recipe=deepcopy(engine.cfg.get('recipe')),recipe_state=deepcopy(engine.recipe_state),
        pairing_group=engine.cfg.get('pairing_group',engine.profile),comparison_family=engine.cfg.get('comparison_family','legacy'),
        test_used_for_selection=False,smoke=engine.cfg['smoke'])
    atomic_json(folder/'summary.json',summary)
    save()
    return summary
