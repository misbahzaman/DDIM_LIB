import torch
import torch.nn as nn
from tqdm.auto import tqdm
from typing import Optional, Tuple, Union, List, Sequence # Added Sequence

from .diffusion import ImprovedDiffusionScheduler


class ImprovedDDPMSampler:
    def __init__(
        self,
        model: nn.Module,
        diffusion_scheduler: ImprovedDiffusionScheduler,
        model_output_type: str = "both",
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.model = model
        self.scheduler = diffusion_scheduler
        self.num_timesteps_trained = diffusion_scheduler.num_timesteps
        self.model_output_type = model_output_type
        self.variance_type_from_scheduler = diffusion_scheduler.variance_type
        self.device = device if device is not None else next(model.parameters()).device
        self.model.to(self.device)

        if self.variance_type_from_scheduler == "learned_range" and self.model_output_type != "both":
            print(f"Warning: Scheduler variance_type is 'learned_range' but model_output_type is '{self.model_output_type}'. "
                  "Ensure model is configured to output 'both' (epsilon and v_params).")

    def _predict_xstart_from_epsilon(self, x_t: torch.Tensor, t: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        assert x_t.shape == epsilon.shape
        sqrt_alphas_cumprod_t = self.scheduler._extract(self.scheduler.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self.scheduler._extract(self.scheduler.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        pred_xstart = (x_t - sqrt_one_minus_alphas_cumprod_t * epsilon) / (sqrt_alphas_cumprod_t + 1e-8)
        return pred_xstart

    @torch.no_grad()
    def _get_model_predictions(self, x_t: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        model_raw_output = self.model(x_t, t)
        pred_epsilon, pred_v_params = None, None
        if self.model_output_type == "epsilon_pred":
            pred_epsilon = model_raw_output
        elif self.model_output_type == "both":
            if model_raw_output.shape[1] % 2 != 0:
                raise ValueError(f"When model_output_type is 'both', expected even number of output channels, got {model_raw_output.shape[1]}")
            pred_epsilon, pred_v_params = torch.chunk(model_raw_output, 2, dim=1)
        else:
            raise ValueError(f"Unsupported model_output_type: {self.model_output_type}")
        return pred_epsilon, pred_v_params

    @torch.no_grad()
    def sample_step(
        self,
        x_t: torch.Tensor,
        t_current_batch: torch.Tensor, # Current timestep values for the batch
        t_prev_batch: torch.Tensor     # Previous (target) timestep values for the batch
    ) -> torch.Tensor:
        self.model.eval()
        pred_epsilon, pred_v_params = self._get_model_predictions(x_t, t_current_batch)

        # 1. Predict x_0 (x_start) using the predicted noise epsilon (evaluated at t_current)
        pred_xstart = self._predict_xstart_from_epsilon(x_t, t_current_batch, pred_epsilon)
        # Clip pred_xstart as recommended for stability
        pred_xstart = torch.clamp(pred_xstart, -1.0, 1.0)

        # 2. Calculate the mean of p_theta(x_{t_prev} | x_t) using generalized coefficients
        # These coefficients depend on both t_current and t_prev
        mean_coef1_jump, mean_coef2_jump, _, log_tilde_beta_jump = \
            self.scheduler.get_jump_step_posterior_parameters(t_current_batch, t_prev_batch, x_t.shape)
        
        model_mean = mean_coef1_jump * pred_xstart + mean_coef2_jump * x_t

        # 3. Determine the variance Sigma_theta(x_{t_prev} | x_t) for p_theta
        model_log_variance = None
        if self.variance_type_from_scheduler == "learned_range":
            if pred_v_params is None:
                raise ValueError("Model must output v_params for 'learned_range' variance type.")
            # Uses log(beta_model_at_t_current) and log_tilde_beta_jump(t_current, t_prev)
            model_log_variance, _ = self.scheduler.get_model_learned_variance_terms(
                pred_v_params, t_current_batch, t_prev_batch, x_t.shape
            )
        elif self.variance_type_from_scheduler == "fixed_small":
            # For a jump, "fixed_small" should use log_tilde_beta_jump
            model_log_variance = log_tilde_beta_jump
        elif self.variance_type_from_scheduler == "fixed_large":
            # For a jump, "fixed_large" should ideally use an effective beta_jump.
            # beta_jump = 1 - alpha_bar_t_current / alpha_bar_t_prev
            # However, the original fixed_large used self.betas[t_current].
            # For consistency with how learned_range uses beta_model_t_current,
            # let's stick to using the model's perspective of beta_t at t_current.
            # This is a point of ambiguity in extending fixed_large to jumps directly from the paper.
            # The DDIM paper is clearer on this. For DDPM ancestral sampling with jumps,
            # using log_tilde_beta_jump for "fixed_small" and the learned interpolation
            # (which uses log_beta_t_current and log_tilde_beta_jump) for "learned_range" is most consistent.
            # If "fixed_large" means using beta_t_current:
            model_log_variance = self.scheduler._extract(self.scheduler.log_beta_t_std, t_current_batch, x_t.shape)
        else:
            raise NotImplementedError(f"Variance type {self.variance_type_from_scheduler} not implemented for sampling.")

        # 4. Sample x_{t_prev}
        noise_for_step = torch.randn_like(x_t)
        # FIX: Nonzero mask should use t_prev_batch
        nonzero_mask = (t_prev_batch != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
        
        x_prev = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise_for_step
        return x_prev

    def _get_sampling_timesteps(self, num_sampling_steps: Optional[int]) -> List[Tuple[int, int]]:
        """
        Generates a list of (t_current, t_prev) tuples for the sampling loop.
        t_current goes from T-1 down to (stride), and t_prev goes from T-1-stride down to 0.
        """
        actual_num_steps = num_sampling_steps if num_sampling_steps is not None else self.num_timesteps_trained
        
        if actual_num_steps > self.num_timesteps_trained:
            print(f"Warning: num_sampling_steps ({actual_num_steps}) > T_trained ({self.num_timesteps_trained}). Using T_trained.")
            actual_num_steps = self.num_timesteps_trained

        # Create a sequence of K timesteps to sample at, from T-1 down to 0.
        # These will be our t_current values.
        # Example: For T=1000, K=100 -> t_current_values = [999, 900, 801, ..., ~0] (approx)
        # More precisely, linspace from T-1 to 0 with K points.
        if actual_num_steps == 1: # Edge case: single step from T-1 to 0
            t_current_values = [self.num_timesteps_trained - 1]
            t_prev_values = [0]
        else:
            t_current_values_float = torch.linspace(self.num_timesteps_trained - 1, 0, actual_num_steps, device=self.device)
            t_current_values = torch.round(t_current_values_float).long().tolist()
            # Ensure unique and sorted descending
            t_current_values = sorted(list(set(t_current_values)), reverse=True)
            if t_current_values[0] < self.num_timesteps_trained -1 and self.num_timesteps_trained -1 not in t_current_values :
                 t_current_values.insert(0, self.num_timesteps_trained -1 ) # Start from T-1
            if t_current_values[-1] != 0 and 0 not in t_current_values :
                 t_current_values.append(0) # Ensure the last step targets 0
            t_current_values = sorted(list(set(t_current_values)), reverse=True) # Re-sort after adding boundary


        # Create (t_current, t_prev) pairs
        # t_prev for a given t_current is the *next* value in the t_current_values sequence,
        # or 0 if t_current is the last non-zero step.
        # Example: if t_current_values = [999, 900, 800, ..., 10, 0]
        # Pair 1: (t_current=999, t_prev=900)
        # Pair 2: (t_current=900, t_prev=800)
        # ...
        # Last Pair: (t_current=10, t_prev=0)
        # The loop will run for t_current in t_current_values[:-1] if t_prev is next, or handle last step.

        timesteps_pairs = []
        # Iterate down to the second to last t_current, as t_prev is the next one.
        for i in range(len(t_current_values) -1):
            timesteps_pairs.append((t_current_values[i], t_current_values[i+1]))
        
        # If the very last t_current_value is not 0, but it should be the final target (e.g. single step K=1),
        # this loop structure might need adjustment. But above logic ensures last t_current is 0.
        # The loop runs for t_current = t_current_values[0]...t_current_values[-2]
        # and t_prev = t_current_values[1]...t_current_values[-1] (which is 0)

        # Example: T=1000, K=3. Linspace(999,0,3) -> [999, 499.5, 0] -> round [999, 500, 0]
        # Pairs: (999, 500), (500, 0)
        # Example: T=1000, K=1000. t_current = [999,998,...,1,0]
        # Pairs: (999,998), (998,997), ..., (1,0)

        return timesteps_pairs


    @torch.no_grad()
    def sample(
        self,
        num_images: int,
        image_shape: Tuple[int, int, int],
        num_sampling_steps: Optional[int] = None,
        clip_final_output: bool = True,
        verbose: bool = True,
    ) -> torch.Tensor:
        self.model.eval()
        C, H, W = image_shape
        
        # Use helper to get (t_current, t_prev) pairs
        sampling_timestep_pairs = self._get_sampling_timesteps(num_sampling_steps)
        actual_num_sampling_iterations = len(sampling_timestep_pairs)

        img = torch.randn(num_images, C, H, W, device=self.device) # Start with random noise x_T (approx)
        
        iterator_desc = f"Improved Sampling ({actual_num_sampling_iterations} steps)"
        iterator = tqdm(sampling_timestep_pairs, desc=iterator_desc, total=actual_num_sampling_iterations, disable=not verbose)

        for t_current_val, t_prev_val in iterator:
            t_current_batch = torch.full((num_images,), t_current_val, device=self.device, dtype=torch.long)
            t_prev_batch = torch.full((num_images,), t_prev_val, device=self.device, dtype=torch.long)
            
            img = self.sample_step(img, t_current_batch, t_prev_batch)

        if clip_final_output:
            img = torch.clamp(img, -1.0, 1.0)
            
        return img.cpu()

# Example usage
if __name__ == '__main__':
    class DummyUNet(nn.Module):
        def __init__(self, in_c, model_c, out_c_base, model_output_type="both"):
            super().__init__()
            self.model_output_type = model_output_type
            actual_out_c = out_c_base * 2 if model_output_type == "both" else out_c_base
            self.conv = nn.Conv2d(in_c, actual_out_c, 1)
        def forward(self, x, t): return self.conv(x)

    C, H, W = 3, 32, 32
    DEVICE = "cpu" # "cuda" if torch.cuda.is_available() else "cpu"
    TRAINED_T = 1000

    print("--- Testing Sampler with 'learned_range' and striding ---")
    model_lr = DummyUNet(C, 64, C, model_output_type="both").to(DEVICE)
    scheduler_lr = ImprovedDiffusionScheduler(
        num_timesteps=TRAINED_T, beta_schedule_type="cosine", variance_type="learned_range", device=DEVICE
    )
    sampler_lr = ImprovedDDPMSampler(
        model=model_lr, diffusion_scheduler=scheduler_lr, model_output_type="both", device=DEVICE
    )
    
    for k_steps in [None, 250, 50, 10, 1]:
        print(f"\nSampling with K={k_steps if k_steps is not None else TRAINED_T} steps:")
        # Test _get_sampling_timesteps
        test_step_pairs = sampler_lr._get_sampling_timesteps(k_steps)
        print(f"Generated {len(test_step_pairs)} step pairs. First few: {test_step_pairs[:3]}, Last few: {test_step_pairs[-3:]}")
        if test_step_pairs:
            assert test_step_pairs[0][0] == TRAINED_T -1, "First t_current should be T-1"
            assert test_step_pairs[-1][1] == 0, "Last t_prev should be 0"

        samples = sampler_lr.sample(2, (C,H,W), num_sampling_steps=k_steps, verbose=True)
        print(f"Output shape (K={k_steps}): {samples.shape}")
        assert samples.shape == (2, C, H, W)
    
    print("\nAll sampler tests finished.")
