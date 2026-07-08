import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import os
import math
from typing import Optional, Dict, Any, Union, Literal

# Assuming these are in the same directory or package structure
from .model import UNet
from .diffusion import ImprovedDiffusionScheduler
from .utils import save_image_grid, save_checkpoint
from .sampler import ImprovedDDPMSampler


class ImprovedTrainer:
    def __init__(
        self,
        model: nn.Module,
        diffusion_scheduler: ImprovedDiffusionScheduler,
        train_dataloader: DataLoader,
        validation_dataloader: Optional[DataLoader] = None,
        lr: float = 1e-4,
        epochs: int = 100,
        device: Optional[Union[str, torch.device]] = None,
        results_folder: str = "./improved_ddpm_results",
        optimizer_type: str = "AdamW",
        model_output_type: str = "both",
        loss_type: Literal["simple", "hybrid", "vlb"] = "hybrid",
        lambda_vlb: float = 0.001,
        gradient_accumulation_steps: int = 1,
        log_every_n_steps: int = 100,
        save_every_n_epochs: int = 5,
        sample_every_n_epochs: int = 5,
        num_samples_to_generate: int = 16,
        image_channels_for_sampling: int = 3,
        image_size_for_sampling: Optional[int] = None,
        use_amp: bool = False,
        grad_clip_norm: Optional[float] = None,
    ):
        self.model = model
        self.scheduler = diffusion_scheduler
        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader
        self.lr = lr
        self.epochs = epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.results_folder = results_folder
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.log_every_n_steps = log_every_n_steps
        self.save_every_n_epochs = save_every_n_epochs
        self.sample_every_n_epochs = sample_every_n_epochs
        self.num_samples_to_generate = num_samples_to_generate
        self.image_channels_for_sampling = image_channels_for_sampling
        self.image_size_for_sampling = image_size_for_sampling
        self.use_amp = use_amp
        self.grad_clip_norm = grad_clip_norm

        self.model_output_type = model_output_type
        self.loss_type = loss_type
        self.lambda_vlb = lambda_vlb
        
        # ... (rest of __init__ is the same) ...
        if self.scheduler.variance_type == "learned_range" and self.model_output_type != "both":
            print(f"Warning: Scheduler variance_type is 'learned_range' but model_output_type is '{self.model_output_type}'.")
        if (self.loss_type in ["hybrid", "vlb"]) and self.scheduler.variance_type != "learned_range":
             print(f"Warning: Using '{self.loss_type}' loss, but scheduler variance_type is '{self.scheduler.variance_type}'.")

        self.model.to(self.device)

        if optimizer_type.lower() == "adam": self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        elif optimizer_type.lower() == "adamw": self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        else: raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

        self.mse_loss_fn = nn.MSELoss(reduction='none')
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp and self.device.type == 'cuda')
        os.makedirs(self.results_folder, exist_ok=True)
        os.makedirs(os.path.join(self.results_folder, "samples"), exist_ok=True)
        os.makedirs(os.path.join(self.results_folder, "checkpoints"), exist_ok=True)
        self.current_epoch = 0
        self.current_step = 0

    # ... (helper methods _get_image_size, _predict_xstart, etc. remain the same) ...
    def _get_image_size_for_sampling(self) -> int:
        if self.image_size_for_sampling: return self.image_size_for_sampling
        try:
            sample_data = next(iter(self.train_dataloader))
            sample_batch = sample_data[0] if isinstance(sample_data, (list, tuple)) else sample_data
            return sample_batch.shape[-1]
        except Exception: return 64
    def _predict_xstart_from_epsilon(self, x_t, t, epsilon):
        sqrt_alphas_cumprod_t = self.scheduler._extract(self.scheduler.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self.scheduler._extract(self.scheduler.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus_alphas_cumprod_t * epsilon) / (sqrt_alphas_cumprod_t + 1e-8)
    def _kl_divergence_gaussians(self, mean1, logvar1, mean2, logvar2):
        var1, var2 = torch.exp(logvar1), torch.exp(logvar2)
        return 0.5 * (logvar2 - logvar1 + (var1 + (mean1 - mean2).pow(2)) / (var2 + 1e-8) - 1.0)
    def calculate_vlb_sigma_term(self, x_start_gt, x_t, t, pred_epsilon, pred_v_params):
        true_posterior_mean_coef1 = self.scheduler._extract(self.scheduler.posterior_mean_coef1_std, t, x_t.shape)
        true_posterior_mean_coef2 = self.scheduler._extract(self.scheduler.posterior_mean_coef2_std, t, x_t.shape)
        true_posterior_mean = true_posterior_mean_coef1 * x_start_gt + true_posterior_mean_coef2 * x_t
        true_posterior_log_variance = self.scheduler._extract(self.scheduler.posterior_log_variance_clipped_tilde_beta_std, t, x_t.shape)
        x_start_pred = self._predict_xstart_from_epsilon(x_t, t, pred_epsilon)
        model_posterior_mean = true_posterior_mean_coef1 * x_start_pred + true_posterior_mean_coef2 * x_t
        if self.scheduler.variance_type == "learned_range":
            if pred_v_params is None: raise ValueError("pred_v_params is required.")
            t_prev_for_vlb = torch.maximum(t - 1, torch.zeros_like(t))
            model_log_variance, _ = self.scheduler.get_model_learned_variance_terms(pred_v_params, t, t_prev_for_vlb, x_t.shape)
        elif self.scheduler.variance_type == "fixed_small": model_log_variance = self.scheduler._extract(self.scheduler.posterior_log_variance_clipped_tilde_beta_std, t, x_t.shape)
        elif self.scheduler.variance_type == "fixed_large": model_log_variance = self.scheduler._extract(self.scheduler.log_beta_t_std, t, x_t.shape)
        else: raise NotImplementedError()
        kl_per_pixel = self._kl_divergence_gaussians(true_posterior_mean, true_posterior_log_variance, model_posterior_mean, model_log_variance)
        return kl_per_pixel.mean(dim=list(range(1, len(kl_per_pixel.shape))))

    def train_one_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_metrics = {"loss_simple": 0.0, "loss_vlb_kl": 0.0, "loss_total": 0.0}
        num_batches = len(self.train_dataloader)
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch + 1}/{self.epochs}", leave=False)

        for batch_idx, data_batch in enumerate(progress_bar):
            images = data_batch[0] if isinstance(data_batch, (list, tuple)) else data_batch
            images = images.to(self.device)
            batch_size = images.shape[0]

            timesteps = torch.randint(0, self.scheduler.num_timesteps, (batch_size,), device=self.device).long()
            noisy_images, noise_gt = self.scheduler.add_noise(images, timesteps)

            with torch.cuda.amp.autocast(enabled=self.use_amp and self.device.type == 'cuda'):
                model_raw_output = self.model(noisy_images, timesteps)
                pred_epsilon, pred_v_params = None, None

                if self.model_output_type == "epsilon_pred":
                    pred_epsilon = model_raw_output
                elif self.model_output_type == "both":
                    pred_epsilon, pred_v_params = torch.chunk(model_raw_output, 2, dim=1)
                else:
                    raise ValueError(f"Unsupported model_output_type: {self.model_output_type}")
                
                if pred_epsilon is None:
                    raise ValueError("pred_epsilon cannot be None for the selected loss configuration.")
                
                loss_simple = self.mse_loss_fn(pred_epsilon, noise_gt).mean()
                
                loss_vlb_kl_batch_mean = torch.tensor(0.0, device=self.device)
                if self.loss_type in ["hybrid", "vlb"]:
                    epsilon_for_vlb = pred_epsilon.detach() if self.loss_type == "hybrid" else pred_epsilon
                    vlb_active_mask = (timesteps > 0)
                    if vlb_active_mask.any():
                        active_pred_v = pred_v_params[vlb_active_mask] if pred_v_params is not None else None
                        vlb_kl_terms = self.calculate_vlb_sigma_term(
                            images[vlb_active_mask], noisy_images[vlb_active_mask],
                            timesteps[vlb_active_mask], epsilon_for_vlb[vlb_active_mask],
                            active_pred_v
                        )
                        loss_vlb_kl_batch_mean = vlb_kl_terms.mean()

                # FIX: Initialize final_loss before the if/elif block to ensure it's always bound.
                final_loss: torch.Tensor = torch.tensor(0.0, device=self.device)
                if self.loss_type == "simple":
                    final_loss = loss_simple
                elif self.loss_type == "hybrid":
                    final_loss = loss_simple + self.lambda_vlb * loss_vlb_kl_batch_mean
                elif self.loss_type == "vlb":
                    final_loss = loss_simple + loss_vlb_kl_batch_mean

            scaled_loss = final_loss / self.gradient_accumulation_steps
            # The 'scale' method expects a Tensor, which final_loss now is guaranteed to be.
            self.scaler.scale(scaled_loss).backward()

            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True) # More efficient

            epoch_metrics["loss_simple"] += loss_simple.item()
            epoch_metrics["loss_vlb_kl"] += loss_vlb_kl_batch_mean.item()
            epoch_metrics["loss_total"] += final_loss.item()
            
            self.current_step += 1
            if self.current_step % self.log_every_n_steps == 0:
                log_dict = {"step_loss": final_loss.item()}
                if self.loss_type != "simple": log_dict["vlb_kl"] = loss_vlb_kl_batch_mean.item()
                progress_bar.set_postfix(log_dict)
        
        for key in epoch_metrics: epoch_metrics[key] /= num_batches
        return epoch_metrics

    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        if self.validation_dataloader is None:
            return None
        self.model.eval()
        total_val_loss = 0.0
        progress_bar = tqdm(self.validation_dataloader, desc="Validating", leave=False)
        for data_batch in progress_bar:
            images = data_batch[0] if isinstance(data_batch, (list, tuple)) else data_batch
            images = images.to(self.device)
            batch_size = images.shape[0]
            timesteps = torch.randint(0, self.scheduler.num_timesteps, (batch_size,), device=self.device).long()
            noisy_images, noise_gt = self.scheduler.add_noise(images, timesteps)
            model_raw_output = self.model(noisy_images, timesteps)
            if self.model_output_type == "both":
                pred_epsilon, _ = torch.chunk(model_raw_output, 2, dim=1)
            else:
                pred_epsilon = model_raw_output
            val_loss = F.mse_loss(pred_epsilon, noise_gt) # Can use F.mse_loss directly here
            total_val_loss += val_loss.item()
        avg_val_loss = total_val_loss / len(self.validation_dataloader)
        self.model.train()
        return avg_val_loss

    def sample_and_save(self, epoch: int, num_samples_to_generate: int):
        print(f"Generating samples for epoch {epoch}...")
        self.model.eval()
        sampler = ImprovedDDPMSampler(model=self.model, diffusion_scheduler=self.scheduler, model_output_type=self.model_output_type, device=self.device)
        img_size = self._get_image_size_for_sampling()
        generated_images = sampler.sample(num_images=num_samples_to_generate, image_shape=(self.image_channels_for_sampling, img_size, img_size), num_sampling_steps=min(100, self.scheduler.num_timesteps), verbose=False)
        save_image_grid(generated_images, os.path.join(self.results_folder, "samples", f"epoch_{epoch:04d}_samples.png"), nrow=int(math.sqrt(num_samples_to_generate)), normalize_range=(-1, 1))
        print(f"Saved samples to {os.path.join(self.results_folder, 'samples')}")
        self.model.train()

    def train(self):
        print(f"Starting Improved DDPM training (loss: {self.loss_type}) on {self.device} for {self.epochs} epochs...")
        for epoch_idx in range(self.epochs):
            self.current_epoch = epoch_idx
            avg_train_metrics = self.train_one_epoch()
            avg_val_loss = self.evaluate()
            train_metrics_str = ", ".join([f"train_{k}: {v:.4f}" for k, v in avg_train_metrics.items()])
            val_metric_str = f"val_loss: {avg_val_loss:.4f}" if avg_val_loss is not None else ""
            print(f"Epoch {epoch_idx + 1}/{self.epochs} - {train_metrics_str}, {val_metric_str}")
            if (epoch_idx + 1) % self.save_every_n_epochs == 0 or epoch_idx == self.epochs - 1:
                checkpoint_path = os.path.join(self.results_folder, "checkpoints", f"model_epoch_{epoch_idx+1}.pth")
                save_checkpoint(model=self.model, optimizer=self.optimizer, epoch=epoch_idx + 1, loss=avg_train_metrics.get("loss_total", 0.0), filepath=checkpoint_path, scaler=self.scaler if self.use_amp and self.device.type == 'cuda' else None)
            if (epoch_idx + 1) % self.sample_every_n_epochs == 0 or epoch_idx == self.epochs - 1:
                 if self.num_samples_to_generate > 0: self.sample_and_save(epoch_idx + 1, self.num_samples_to_generate)
        print("Training finished.")
        final_model_path = os.path.join(self.results_folder, "final_model_state_dict.pth")
        torch.save(self.model.state_dict(), final_model_path)
        print(f"Saved final model state_dict to {final_model_path}")
