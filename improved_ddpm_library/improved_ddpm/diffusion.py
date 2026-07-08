import torch
import torch.nn.functional as F
import math
from typing import Tuple, Dict, Literal, Optional, Union

def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)

def cosine_beta_schedule(timesteps: int, s: float = 0.008, clip_beta_max: float = 0.999) -> torch.Tensor:
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alpha_bar = torch.cos(((steps + s) / (1 + s)) * math.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    return torch.clip(betas, min=0.0, max=clip_beta_max).float()


class ImprovedDiffusionScheduler:
    def __init__(
        self,
        num_timesteps: int,
        beta_schedule_type: Literal["linear", "cosine"] = "cosine",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        cosine_s: float = 0.008,
        variance_type: Literal["fixed_small", "fixed_large", "learned_range"] = "learned_range",
        device: Optional[Union[str, torch.device]] = None
    ):
        self.num_timesteps = num_timesteps
        self.beta_schedule_type = beta_schedule_type
        self.variance_type = variance_type
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if beta_schedule_type == "linear":
            self.betas = linear_beta_schedule(num_timesteps, beta_start, beta_end).to(self.device)
        elif beta_schedule_type == "cosine":
            self.betas = cosine_beta_schedule(num_timesteps, s=cosine_s).to(self.device)
        else:
            raise ValueError(f"Unknown beta_schedule_type: {beta_schedule_type}")

        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0).to(self.device)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(self.device)

        # For q(x_{t-1} | x_t, x_0) - standard single step
        self.posterior_mean_coef1_std = (torch.sqrt(self.alphas_cumprod_prev) * self.betas / (1.0 - self.alphas_cumprod)).to(self.device)
        self.posterior_mean_coef2_std = (torch.sqrt(self.alphas) * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)).to(self.device)
        self.posterior_variance_tilde_beta_std = ( (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod) * self.betas ).to(self.device)
        self.posterior_log_variance_clipped_tilde_beta_std = torch.log(
            torch.maximum(self.posterior_variance_tilde_beta_std, torch.tensor(1e-20, device=self.device))
        ).to(self.device)
        
        self.log_beta_t_std = torch.log(
            torch.maximum(self.betas, torch.tensor(1e-20, device=self.device))
        ).to(self.device)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        batch_size = t.shape[0]
        out = a.gather(0, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    def add_noise(self, original_images: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(original_images, device=original_images.device)
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, original_images.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, original_images.shape)
        noisy_images = sqrt_alphas_cumprod_t * original_images + sqrt_one_minus_alphas_cumprod_t * noise
        return noisy_images, noise

    def get_standard_posterior_parameters(self, t: torch.Tensor, x_shape: Tuple) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ Returns standard (t -> t-1) posterior coefficients and variances. """
        posterior_mean_coef1 = self._extract(self.posterior_mean_coef1_std, t, x_shape)
        posterior_mean_coef2 = self._extract(self.posterior_mean_coef2_std, t, x_shape)
        posterior_variance_tilde_beta = self._extract(self.posterior_variance_tilde_beta_std, t, x_shape)
        posterior_log_variance_clipped_tilde_beta = self._extract(self.posterior_log_variance_clipped_tilde_beta_std, t, x_shape)
        return posterior_mean_coef1, posterior_mean_coef2, posterior_variance_tilde_beta, posterior_log_variance_clipped_tilde_beta

    def get_jump_step_posterior_parameters(
            self, t_current: torch.Tensor, t_prev: torch.Tensor, x_shape: Tuple
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculates coefficients and variance for a jump step q(x_{t_prev} | x_{t_current}, x_0).
        Returns: (mean_coef1, mean_coef2, posterior_variance_tilde_beta_jump, posterior_log_variance_clipped_tilde_beta_jump)
        """
        # alpha_bar_t_current and alpha_bar_t_prev need to be extracted for each item in batch
        # as t_current and t_prev can be vectors.
        alpha_bar_t_current = self._extract(self.alphas_cumprod, t_current, x_shape)
        # For t_prev = -1 (representing hypothetical step before x0 for boundary condition), alpha_bar_t_prev = 1.0
        # Our t_prev will always be >= 0 from the sampling loop.
        alpha_bar_t_prev = self._extract(self.alphas_cumprod, t_prev, x_shape)
        # Handle t_prev = -1 case if it were to occur (e.g. for L_0 calculation not done here)
        # If t_prev is -1, alphas_cumprod[-1] would be error.
        # We ensure t_prev >=0 in sampler. For t_prev=0, alphas_cumprod[0] is fine.
        # If any t_prev is -1 (should not happen from sampler):
        # alpha_bar_t_prev = torch.where(t_prev.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) == -1,
        #                               torch.ones_like(alpha_bar_t_prev),
        #                               alpha_bar_t_prev)


        # Effective single-step alpha for the jump: alpha_t_jump = alpha_bar_t_current / alpha_bar_t_prev
        # Add epsilon to prevent division by zero if alpha_bar_t_prev is somehow zero (should not be if schedule is sane)
        alpha_t_jump = alpha_bar_t_current / (alpha_bar_t_prev + 1e-8)

        # Coefficients for posterior mean: mu_jump = coef1 * x_0 + coef2 * x_t_current
        # Coef1 = sqrt(alpha_bar_t_prev) * (1 - alpha_t_jump) / (1 - alpha_bar_t_current)
        # Coef2 = sqrt(alpha_t_jump) * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t_current)
        # Add epsilon for stability in denominators
        denominator_common = (1.0 - alpha_bar_t_current + 1e-8)
        
        posterior_mean_coef1_jump = (torch.sqrt(alpha_bar_t_prev) * (1.0 - alpha_t_jump)) / denominator_common
        posterior_mean_coef2_jump = (torch.sqrt(alpha_t_jump) * (1.0 - alpha_bar_t_prev)) / denominator_common

        # Posterior variance for the jump: beta_tilde_jump
        # beta_tilde_jump = (1 - alpha_bar_t_prev) / (1 - alpha_bar_t_current) * (1 - alpha_t_jump)
        posterior_variance_tilde_beta_jump = ((1.0 - alpha_bar_t_prev) / denominator_common) * (1.0 - alpha_t_jump)
        
        # Clip for log
        posterior_log_variance_clipped_tilde_beta_jump = torch.log(
            torch.maximum(posterior_variance_tilde_beta_jump, torch.tensor(1e-20, device=self.device))
        )
        
        return posterior_mean_coef1_jump, posterior_mean_coef2_jump, posterior_variance_tilde_beta_jump, posterior_log_variance_clipped_tilde_beta_jump

    def get_model_learned_variance_terms(
        self,
        model_output_v_params: torch.Tensor,
        t_current: torch.Tensor,    # Current timestep for model evaluation
        t_prev: torch.Tensor,       # Target previous timestep for the jump
        x_shape: Tuple
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes model log variance and variance for p_theta(x_{t_prev}|x_{t_current})
        using the learned 'v' and jump-specific beta_tilde.
        Sigma_theta_jump = exp(v * log(beta_model_t_current) + (1-v) * log(beta_tilde_jump)) I
        """
        if self.variance_type != "learned_range":
            raise ValueError("get_model_learned_variance_terms should only be called for variance_type='learned_range'")

        # log(beta_t_model) - this is beta from the original schedule at t_current
        log_beta_model_t_current = self._extract(self.log_beta_t_std, t_current, x_shape)

        # log(beta_tilde_jump) - this is the effective tilde_beta for the jump t_current -> t_prev
        _, _, _, log_tilde_beta_jump = self.get_jump_step_posterior_parameters(t_current, t_prev, x_shape)
        
        v_pred = model_output_v_params # Raw 'v' output from the model

        model_log_variance = v_pred * log_beta_model_t_current + (1.0 - v_pred) * log_tilde_beta_jump
        model_variance = torch.exp(model_log_variance)
        
        return model_log_variance, model_variance

# Example Usage
if __name__ == '__main__':
    scheduler = ImprovedDiffusionScheduler(num_timesteps=1000, beta_schedule_type="cosine", variance_type="learned_range", device="cpu")
    B, C, H, W = 2, 3, 16, 16
    x_shape_ex = (B,C,H,W)
    
    print("\n--- Testing Jump Step Posterior Parameters ---")
    t_current_ex = torch.tensor([500, 500], device=scheduler.device) # Example current timesteps
    t_prev_ex_single_step = torch.tensor([499, 499], device=scheduler.device) # t-1
    t_prev_ex_jump = torch.tensor([450, 400], device=scheduler.device)    # t-stride

    # For single step (t_prev = t_current - 1)
    m_c1_s, m_c2_s, pv_tb_s, log_pv_tb_s = scheduler.get_standard_posterior_parameters(t_current_ex, x_shape_ex)

    # For jump (t_prev = t_current - 1, should be same as standard)
    jm_c1_s, jm_c2_s, jpv_tb_s, jlog_pv_tb_s = scheduler.get_jump_step_posterior_parameters(t_current_ex, t_prev_ex_single_step, x_shape_ex)
    
    assert torch.allclose(m_c1_s, jm_c1_s, atol=1e-5), "Jump coef1 mismatch for single step"
    assert torch.allclose(m_c2_s, jm_c2_s, atol=1e-5), "Jump coef2 mismatch for single step"
    assert torch.allclose(pv_tb_s, jpv_tb_s, atol=1e-5), "Jump tilde_beta mismatch for single step"
    print("Jump step parameters match standard for t_prev = t_current - 1.")

    # For actual jump
    jm_c1, jm_c2, jpv_tb, jlog_pv_tb = scheduler.get_jump_step_posterior_parameters(t_current_ex, t_prev_ex_jump, x_shape_ex)
    print("Jump Mean Coef1 shape:", jm_c1.shape)
    print("Jump Tilde Beta shape:", jpv_tb.shape)
    assert jm_c1.shape == x_shape_ex
    assert jpv_tb.shape == x_shape_ex

    print("\n--- Testing Model Learned Variance for Jump Step ---")
    dummy_v_pred = torch.rand(B,C,H,W, device=scheduler.device) * 0.5 # Model output 'v'
    
    model_log_var_jump, model_var_jump = scheduler.get_model_learned_variance_terms(
        dummy_v_pred, t_current_ex, t_prev_ex_jump, x_shape_ex
    )
    print("Model Learned Log Variance (Jump) shape:", model_log_var_jump.shape)
    assert model_log_var_jump.shape == x_shape_ex
    assert not torch.isnan(model_log_var_jump).any() and not torch.isinf(model_log_var_jump).any()
    print("Model learned variance for jump step seems okay.")
    print("All scheduler tests passed.")

