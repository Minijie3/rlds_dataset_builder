from math import sqrt
from random import choice
from pathlib import Path
from shutil import rmtree
import wandb
from tqdm import tqdm

# from beartype import beartype

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.utils import make_grid, save_image

import torchvision.transforms as T

from laq_model.optimizer import get_optimizer

from ema_pytorch import EMA

from laq_model.data import MultiFeatureDataLoader

from accelerate import Accelerator, DistributedDataParallelKwargs

from einops import rearrange


def exists(val):
    return val is not None

def noop(*args, **kwargs):
    pass

def cycle(dl):
    while True:
        for data in dl:
            yield data

def accum_log(log, new_logs):
    for key, new_value in new_logs.items():
        old_value = log.get(key, 0.)
        log[key] = old_value + new_value
    return log

# main trainer class

# @beartype
class LAQTrainer(nn.Module):
    def __init__(
        self,
        vae,
        *,
        num_train_steps,
        batch_size,
        folder,
        traj_info=None,
        train_on_images=False,
        lr=3e-4,
        grad_accum_every=1,
        wd=0.,
        max_grad_norm=0.5,
        discr_max_grad_norm=None,
        save_results_every=50,
        save_model_every=9998,
        results_folder='./results',
        use_ema=True,
        ema_update_after_step=0,
        ema_update_every=1,
        accelerate_kwargs: dict=dict(),
        weights=None,
        offsets=None,
    ):
        super().__init__()
        image_size = vae.image_size

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(**accelerate_kwargs, kwargs_handlers=[ddp_kwargs])

        self.vae = vae
        self.results_folder_str = results_folder
        self.lr = lr

        self.use_ema = use_ema
        if self.is_main and use_ema:
            self.ema_vae = EMA(vae, update_after_step=ema_update_after_step, update_every=ema_update_every)

        self.register_buffer('steps', torch.Tensor([0]))

        self.num_train_steps = num_train_steps
        self.batch_size = batch_size
        self.grad_accum_every = grad_accum_every

        self.vae.discr = None  # this seems to be missing

        if exists(self.vae.discr):
            all_parameters = set(vae.parameters())
            discr_parameters = set(vae.discr.parameters())
            vae_parameters = all_parameters - discr_parameters

            self.vae_parameters = vae_parameters

            self.optim = get_optimizer(vae_parameters, lr=lr, wd=wd)
            self.discr_optim = get_optimizer(discr_parameters, lr=lr, wd=wd)
        else:
            self.vae_parameters = set(vae.parameters())
            self.optim = get_optimizer(self.vae_parameters, lr=lr, wd=wd)

        self.max_grad_norm = max_grad_norm
        self.discr_max_grad_norm = discr_max_grad_norm

        self.dl = MultiFeatureDataLoader(
            root_folder=folder,
            image_size=image_size,
            batch_size=batch_size,
            offset=offsets,
            num_workers=4
        )

        self.valid_dl = MultiFeatureDataLoader(
            root_folder=folder,
            image_size=image_size,
            batch_size=batch_size,
            offset=offsets,
            num_workers=4
        )

        if exists(self.vae.discr):
            (
                self.vae,
                self.optim,
                self.discr_optim,
            ) = self.accelerator.prepare(
                self.vae,
                self.optim,
                self.discr_optim,
            )
        else:
            (
                self.vae,
                self.optim,
            ) = self.accelerator.prepare(
                self.vae,
                self.optim,
            )

        self.dl_iter = iter(self.dl)
        self.valid_dl_iter = iter(self.valid_dl)

        self.save_model_every = save_model_every
        self.save_results_every = save_results_every

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(parents=True, exist_ok=True)

    def save(self, path):
        if not self.accelerator.is_local_main_process:
            return

        if exists(self.vae.discr):
            pkg = dict(
                model=self.accelerator.get_state_dict(self.vae),
                optim=self.optim.state_dict(),
                discr_optim=self.discr_optim.state_dict(),
                steps=self.steps.item()
            )
        else:
            pkg = dict(
                model=self.accelerator.get_state_dict(self.vae),
                optim=self.optim.state_dict(),
                steps=self.steps.item()
            )

        torch.save(pkg, path)

    def load(self, path):
        path = Path(path)
        assert path.exists()
        pkg = torch.load(path)

        vae = self.accelerator.unwrap_model(self.vae)
        vae.load_state_dict(pkg['model'])

        self.optim.load_state_dict(pkg['optim'])
        if exists(self.vae.discr):
            self.discr_optim.load_state_dict(pkg['discr_optim'])

    def print(self, msg):
        self.accelerator.print(msg)

    @property
    def device(self):
        return self.accelerator.device

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def train_step(self):
        device = self.device

        steps = int(self.steps.item())

        self.vae.train()

        # logs

        logs = {}

        # update vae (generator)

        for _ in range(self.grad_accum_every):
            feature_name, img = next(self.dl_iter)
            img = img.to(device)

            # with self.accelerator.autocast():
            loss, num_unique_indices = self.vae(
                img,
                step=steps,
            )

            self.accelerator.backward(loss / self.grad_accum_every)

            accum_log(logs, {'loss': loss.item() / self.grad_accum_every})
            accum_log(logs, {'num_unique_indices': num_unique_indices})
            logs['feature'] = feature_name

        if exists(self.max_grad_norm):
            self.accelerator.clip_grad_norm_(self.vae.parameters(), self.max_grad_norm)

        self.optim.step()
        self.optim.zero_grad()

        # if self.is_main:  # Ensure only the main process logs in a distributed setting
        #     wandb.log(logs)

        if self.is_main and self.use_ema:
            self.ema_vae.update()

        if self.is_main and not (steps % self.save_results_every):
            unwrapped_vae = self.accelerator.unwrap_model(self.vae)
            vaes_to_evaluate = ((unwrapped_vae, str(steps)),)

            if self.use_ema:
                vaes_to_evaluate = ((self.ema_vae.ema_model, f'{steps}.ema'),) + vaes_to_evaluate

            for model, filename in vaes_to_evaluate:
                model.eval()

                feature_name, valid_data = next(self.valid_dl_iter)
                valid_data = valid_data.to(device)

                recons = model(valid_data, return_recons_only = True)

                if 'image' in feature_name:
                    imgs_and_recons = torch.stack((valid_data[:, :, 0], valid_data[:, :, -1], recons), dim=0)
                    imgs_and_recons = rearrange(imgs_and_recons, 'r b ... -> (b r) ...')
                    imgs_and_recons = imgs_and_recons.detach().cpu().float().clamp(0., 1.)
                    grid = make_grid(imgs_and_recons, nrow=3, normalize=True, value_range=(0, 1))

                    logs['reconstructions'] = grid
                    save_image(grid, str(self.results_folder / f'{filename}_{feature_name}.png'))

                if 'depth' in feature_name:
                    depth_imgs_and_recons = torch.stack((valid_data[:, :, 0], valid_data[:, :, -1], recons), dim=0)
                    depth_imgs_and_recons = rearrange(depth_imgs_and_recons, 'r b ... -> (b r) ...')
                    depth_imgs_and_recons = depth_imgs_and_recons.detach().cpu().float()
                    
                    # Normalize depth features for visualization
                    depth_min = depth_imgs_and_recons.min()
                    depth_max = depth_imgs_and_recons.max()
                    depth_imgs_and_recons = (depth_imgs_and_recons - depth_min) / (depth_max - depth_min + 1e-8)
                    
                    depth_grid = make_grid(depth_imgs_and_recons, nrow=3, normalize=False, value_range=(0, 1))
                    logs['depth_reconstructions'] = depth_grid
                    save_image(depth_grid, str(self.results_folder / f'{filename}_{feature_name}.png'))

                if 'sam' in feature_name:
                    sam_first = valid_data[:, 0, 0, :, :]  # (b, 256, 256)
                    sam_last = valid_data[:, 0, -1, :, :]   # (b, 256, 256)
                    
                    # Apply same processing as reference: mean along dim=0 and reshape to 16x16
                    sam_first_avg = sam_first.mean(dim=1).reshape(sam_first.shape[0], 16, 16)  # (b, 16, 16)
                    sam_last_avg = sam_last.mean(dim=1).reshape(sam_last.shape[0], 16, 16)     # (b, 16, 16)
                    recons_avg = recons[:, 0, :, :].mean(dim=1).reshape(recons.shape[0], 16, 16)           # (b, 16, 16)
                    
                    # Stack for visualization: first frame, last frame, reconstruction
                    sam_imgs_and_recons = torch.stack((
                        sam_first_avg.unsqueeze(1),  # Add channel dim: (b, 1, 16, 16)
                        sam_last_avg.unsqueeze(1),   # (b, 1, 16, 16)
                        recons_avg.unsqueeze(1)      # (b, 1, 16, 16)
                    ), dim=0)  # (3, b, 1, 16, 16)
                    
                    sam_imgs_and_recons = rearrange(sam_imgs_and_recons, 'r b c h w -> (b r) c h w')
                    sam_imgs_and_recons = sam_imgs_and_recons.detach().cpu().float()
                    
                    # Normalize for visualization
                    sam_min = sam_imgs_and_recons.min()
                    sam_max = sam_imgs_and_recons.max()
                    sam_imgs_and_recons = (sam_imgs_and_recons - sam_min) / (sam_max - sam_min + 1e-8)
                    
                    sam_grid = make_grid(sam_imgs_and_recons, nrow=3, normalize=False, value_range=(0, 1))
                    logs['sam_reconstructions'] = sam_grid
                    save_image(sam_grid, str(self.results_folder / f'{filename}_{feature_name}.png'))

        # save model every so often
        if self.is_main and not (steps % self.save_model_every):
            state_dict = self.vae.state_dict()
            model_path = str(self.results_folder / f'vae.{steps}.pt')
            torch.save(state_dict, model_path)

            if self.use_ema:
                ema_state_dict = self.ema_vae.state_dict()
                model_path = str(self.results_folder / f'vae.{steps}.ema.pt')
                torch.save(ema_state_dict, model_path)

            self.print(f'{steps}: saving model to {str(self.results_folder)}')

        self.steps += 1
        return logs

    def train(self, log_fn=noop):
        device = next(self.vae.parameters()).device
        
        total_steps = self.num_train_steps
        current_steps = self.steps
        
        if hasattr(total_steps, 'item'):
            total_steps = total_steps.item()
        if hasattr(current_steps, 'item'):
            current_steps = current_steps.item()
        
        total_steps = int(total_steps)
        current_steps = int(current_steps)
        
        with tqdm(total=total_steps, initial=current_steps) as pbar:
            while self.steps < self.num_train_steps:
                logs = self.train_step()
                log_fn(logs)
                
                pbar.update(1)
                
                if logs:
                    formatted_logs = {}
                    for key, value in logs.items():
                        if torch.is_tensor(value):
                            if value.numel() == 1:
                                formatted_logs[key] = value.item()
                            else:
                                formatted_logs[key] = f"Tensor{list(value.shape)}"
                        else:
                            formatted_logs[key] = value
                    pbar.set_postfix(formatted_logs)

        self.print('training complete')
        # if self.accelerator.is_main_process:
        #     wandb.finish()