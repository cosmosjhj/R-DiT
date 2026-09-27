"""EMA sampling with the pinned official ODE, CFG and VA-VAE decoder implementations."""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
from datetime import timedelta
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent.parent
sys.path.insert(0,str(ROOT/'runtime'))
from flow_model import RecursiveFlow
from recursion_schedule import RecursionSchedule
from budget_schedule import MatchedEulerCFG
from transport import create_transport,Sampler
from autoencoder import AutoencoderKL
from sample_archive import pack_images

def load_decoder(path,device):
    decoder=AutoencoderKL(embed_dim=32,ch_mult=(1,1,2,2,4))
    weights=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    weights=weights.get('state_dict',weights)
    # Official checkpoint includes training-only foundation/loss networks.
    expected=decoder.state_dict()
    decoder.load_state_dict({k:weights[k] for k in expected},strict=True)
    return decoder.eval().requires_grad_(False).to(device)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--num-samples',type=int,default=50000);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--decoder',default=str(REPO/'data/pretrained/vavae/vavae-imagenet256-f16d32-dinov2.pt'))
    p.add_argument('--steps',type=int,choices=(50,),default=50)
    p.add_argument('--cfg-scale',type=float,choices=(10.,15.,20.),default=10.)
    p.add_argument('--expected-checkpoint-step',type=int,choices=(160,80000),default=80000)
    a=p.parse_args()
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=30),device_id=device)
    torch.set_grad_enabled(False);torch.manual_seed(rank)
    torch.backends.cuda.matmul.allow_tf32=True
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    assert checkpoint['config']['model_type']=='rdit-7l-dynamic'
    config=checkpoint['config']
    schedule=RecursionSchedule.from_dict(config['recursion_schedule'])
    if checkpoint['step'] != a.expected_checkpoint_step or (a.expected_checkpoint_step != 80000 and a.num_samples > 64):
        raise ValueError('Production evaluation requires 80K; the 160-step probe is limited to 64 images')
    model=RecursiveFlow(qknorm=config['qknorm'],max_recursion_steps=config['recursion_capacity']).to(device).eval()
    model.load_state_dict(checkpoint['ema'],strict=True)
    stats=checkpoint['latent_stats'];mean=stats['mean'].to(device);std=stats['std'].to(device)
    step=checkpoint['step'];del checkpoint
    decoder=load_decoder(a.decoder,device)
    transport=create_transport('Linear','velocity',None,None,None,use_cosine_loss=True,use_lognorm=True)
    sample_fn=Sampler(transport).sample_ode(sampling_method='euler',num_steps=a.steps,atol=1e-6,rtol=1e-3,reverse=False,timestep_shift=.3)
    # The bound sampler exposes its original CPU grid, including the 0.3 shift.
    # Precompute depths once without changing the solver, CFG, or model timesteps.
    model_fn=MatchedEulerCFG(model,schedule,sample_fn.__self__.t)
    if sum(model_fn.depths)/len(model_fn.depths) != 4.:
        raise ValueError('Actual sampler recursion budget must match fixed R4 exactly')
    out=Path(a.output);images=out/'images';images.mkdir(parents=True,exist_ok=True)
    manifest=dict(checkpoint=str(Path(a.checkpoint).resolve()),checkpoint_step=step,weight_source='ema',
        num_samples=a.num_samples,world_size=world,batch_size=a.batch_size,precision='float32 with TF32 matmul',
        seed_per_rank='rank',ode='euler',num_time_points=a.steps,timestep_shift=.3,
        cfg_scale=a.cfg_scale,cfg_interval_start=.11,cfg_channels=3,decoder=str(Path(a.decoder).resolve()),
        normalization='checkpoint latent_stats: samples * std + mean',
        recursion=schedule.as_dict(),evaluation_depth_plan=model_fn.plan,
        depths_per_euler_evaluation=model_fn.depths,
        average_sampling_depth=sum(model_fn.depths)/len(model_fn.depths))
    manifest_path=out/'sampling-config.json'
    if rank==0:
        if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
            raise ValueError('Existing sample directory has a different configuration')
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    if world>1:dist.barrier()
    total_batch=a.batch_size*world
    iterations=math.ceil(a.num_samples/total_batch)
    started=time.monotonic()
    for iteration in range(iterations):
        indices=[iteration*total_batch+i*world+rank for i in range(a.batch_size)]
        z=torch.randn(a.batch_size,32,16,16,device=device)
        y=torch.randint(0,1000,(a.batch_size,),device=device)
        # Draw RNG for completed batches too, so an interrupted run can resume exactly.
        pending=[index for index in indices if index<a.num_samples and not (images/f'{index:06d}.png').exists()]
        if pending:
            z=torch.cat([z,z]);y=torch.cat([y,torch.full_like(y,1000)])
            model_fn.reset()
            samples=sample_fn(z,model_fn,y=y,cfg_scale=a.cfg_scale,cfg_interval=True,cfg_interval_start=.11)[-1]
            model_fn.check_complete()
            samples=samples.chunk(2)[0]*std+mean
            decoded=decoder.decode(samples)
            if not torch.isfinite(decoded).all():raise FloatingPointError('Nonfinite decoded samples')
            pixels=torch.clamp(127.5*decoded+128.,0,255).permute(0,2,3,1).to('cpu',dtype=torch.uint8).numpy()
            for index,pixel in zip(indices,pixels):
                if index<a.num_samples:
                    path=images/f'{index:06d}.png';tmp=path.with_suffix('.tmp')
                    Image.fromarray(pixel).save(tmp,format='PNG');tmp.replace(path)
        if rank==0 and ((iteration+1)%20==0 or iteration+1==iterations):
            print(json.dumps(dict(batch=iteration+1,total_batches=iterations,elapsed_sec=time.monotonic()-started)),flush=True)
    if world>1:dist.barrier()
    if rank==0:
        # Stream the identical uint8 pixels into NPZ without a second 9.2 GiB NPY file.
        target=out/f'samples-{a.num_samples}.npz'
        pack_images(images,target,a.num_samples)
        print(f'Completed exactly {a.num_samples} images: {target}',flush=True)
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
