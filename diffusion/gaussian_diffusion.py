# Modified from OpenAI's diffusion repos
#     GLIDE: https://github.com/openai/glide-text2im/blob/main/glide_text2im/gaussian_diffusion.py
#     ADM:   https://github.com/openai/guided-diffusion/blob/main/guided_diffusion
#     IDDPM: https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py


import math

import numpy as np
import torch as th
import torch.nn.functional as F
import enum

from .diffusion_utils import discretized_gaussian_log_likelihood, normal_kl

import random

def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def _reduce_stream_loss_to_batch(loss, batch_size):
    if not th.is_tensor(loss) or loss.shape[0] == batch_size:
        return loss
    if loss.shape[0] % batch_size != 0:
        raise RuntimeError(
            f"Cannot reduce hidden-stream loss with batch {loss.shape[0]} to batch {batch_size}."
        )
    stream_count = loss.shape[0] // batch_size
    return loss.reshape(batch_size, stream_count, *loss.shape[1:]).mean(dim=1)


def _normalize_k_schedule_name(schedule):
    return str(schedule).strip().lower().replace("-", "_")


def _build_k_split_grid(
    depth,
    *,
    schedule="random_uniform",
    power=2.0,
    beta_a=2.0,
    beta_b=2.0,
    device=None,
):
    """
    Build start positions k and physical step sizes dk for the recursive ODE grid.

    The returned tensors both have length ``depth``. ``k_values[i]`` is the start
    of the i-th interval and ``dk_values[i]`` is the interval width to the next
    endpoint. All schedules cover exactly [0, 1].
    """
    if depth < 1:
        raise ValueError(f"k split depth must be >= 1, got {depth}")

    device = th.device("cpu") if device is None else device
    dtype = th.float32
    one = th.ones(1, device=device, dtype=dtype)
    zero = th.zeros(1, device=device, dtype=dtype)

    if depth == 1:
        return zero, one

    schedule = _normalize_k_schedule_name(schedule)
    power = float(power)
    beta_a = float(beta_a)
    beta_b = float(beta_b)

    if schedule in {"random", "random_uniform"}:
        endpoints = th.cat([th.rand(depth - 1, device=device, dtype=dtype).sort()[0], one])
    else:
        u = th.arange(1, depth + 1, device=device, dtype=dtype) / float(depth)

        if schedule == "uniform":
            endpoints = u
        elif schedule == "front_loaded":
            if power <= 0:
                raise ValueError(f"k_schedule_power must be > 0 for {schedule}, got {power}")
            endpoints = u.pow(power)
        elif schedule == "back_loaded":
            if power <= 0:
                raise ValueError(f"k_schedule_power must be > 0 for {schedule}, got {power}")
            endpoints = 1.0 - (1.0 - u).pow(power)
        elif schedule == "cosine":
            endpoints = 0.5 - 0.5 * th.cos(math.pi * u)
        elif schedule == "beta":
            if beta_a <= 0 or beta_b <= 0:
                raise ValueError(
                    f"k_schedule_beta_a and k_schedule_beta_b must be > 0, got {beta_a}, {beta_b}"
                )
            alpha = th.tensor(beta_a, device=device, dtype=dtype)
            beta = th.tensor(beta_b, device=device, dtype=dtype)
            random_points = th.distributions.Beta(alpha, beta).sample((depth - 1,)).sort()[0]
            endpoints = th.cat([random_points, one])
        else:
            raise ValueError(
                f"Unknown k_schedule '{schedule}'. Choose one of: "
                "uniform, random_uniform, front_loaded, back_loaded, cosine, beta."
            )

    k_values = th.cat([zero, endpoints[:-1]])
    dk_values = endpoints - k_values
    return k_values, dk_values


def _normalize_recursion_step_schedule(schedule):
    return str(schedule).strip().lower().replace("-", "_")


def timestep_recursion_depths(
    t,
    num_timesteps,
    average_depth,
    delta=0.0,
    schedule="constant",
):
    """
    Map diffusion timesteps to integer recursion depths.

    ``average_depth`` is the midpoint of the schedule. With ``delta > 0``,
    ``early`` gives more recursion to low timestep indices and ``late`` gives
    more recursion to high timestep indices.
    """
    schedule = _normalize_recursion_step_schedule(schedule)
    average_depth = float(average_depth)
    delta = float(delta)

    if schedule in {"constant", "none"} or delta == 0.0:
        depths = th.full_like(t, average_depth, dtype=th.float32)
    elif schedule in {"early", "late"}:
        denom = max(int(num_timesteps) - 1, 1)
        t_frac = t.to(dtype=th.float32) / float(denom)
        direction = 1.0 - 2.0 * t_frac
        if schedule == "late":
            direction = -direction
        depths = average_depth + delta * direction
    else:
        raise ValueError(
            f"Unknown recursion_step_schedule '{schedule}'. "
            "Choose one of: constant, early, late."
        )

    return depths.round().clamp(min=1).to(dtype=th.long)


def max_timestep_recursion_depth(average_depth, delta=0.0, schedule="constant"):
    schedule = _normalize_recursion_step_schedule(schedule)
    average_depth = float(average_depth)
    delta = abs(float(delta))
    if schedule in {"constant", "none"} or delta == 0.0:
        return max(1, int(round(average_depth)))
    if schedule not in {"early", "late"}:
        raise ValueError(
            f"Unknown recursion_step_schedule '{schedule}'. "
            "Choose one of: constant, early, late."
        )
    return max(1, int(math.ceil(average_depth + delta)))


_RECURSION_TRAINING_KWARGS = {
    "recursive_weight",
    "max_recursion_steps",
    "recursion_step_delta",
    "recursion_step_schedule",
    "hidden_state_recursion",
    "stochastic_depth",
    "lambda_distill",
    "distill_hidden",
    "k_schedule",
    "k_schedule_power",
    "k_schedule_beta_a",
    "k_schedule_beta_b",
    "recursion_consistency_weight",
    "recursion_consistency_samples",
    "recursion_consistency_loss",
    "recursion_consistency_teacher",
    "recursion_consistency_detach_target",
    "recursion_consistency_detach_input",
    "recursion_consistency_fixed_dropout",
    "recursion_consistency_clip",
}


def _strip_recursion_training_kwargs(model_kwargs):
    current_kwargs = model_kwargs.copy()
    for key in _RECURSION_TRAINING_KWARGS:
        current_kwargs.pop(key, None)
    return current_kwargs


def _sample_force_drop_ids(model, labels):
    module = _analysis_model_module(model)
    y_embedder = getattr(module, "y_embedder", None)
    dropout_prob = float(getattr(y_embedder, "dropout_prob", 0.0))
    if dropout_prob <= 0.0:
        return None
    return (th.rand(labels.shape, device=labels.device) < dropout_prob).to(dtype=th.long)


def _hidden_consistency_distance(coarse_hidden, fine_hidden, loss_type):
    loss_type = str(loss_type).strip().lower().replace("-", "_")
    if loss_type in {"mse", "l2"}:
        return mean_flat((coarse_hidden.float() - fine_hidden.float()) ** 2)
    if loss_type in {"cos", "cosine"}:
        coarse_h = F.normalize(coarse_hidden.float(), dim=-1)
        fine_h = F.normalize(fine_hidden.float(), dim=-1)
        return mean_flat(1.0 - (coarse_h * fine_h).sum(dim=-1))
    if loss_type in {"smooth_l1", "huber"}:
        return mean_flat(
            F.smooth_l1_loss(
                coarse_hidden.float(),
                fine_hidden.float(),
                reduction="none",
            )
        )
    raise ValueError(
        f"Unknown recursion_consistency_loss '{loss_type}'. "
        "Choose one of: mse, cosine, smooth_l1."
    )


def _analysis_model_module(model):
    module = model
    for _ in range(4):
        module = getattr(module, "__self__", module)
        module = getattr(module, "module", module)
        wrapped_model = getattr(module, "model", None)
        if wrapped_model is None:
            return module
        module = wrapped_model
    return module


def _last_recur_alpha_stats(model):
    return getattr(_analysis_model_module(model), "_last_recur_alpha_stats", None)


def _last_layer_drift_stats(model):
    return getattr(_analysis_model_module(model), "_last_layer_drift_stats", None)


def _batch_stat_dict(values, prefix):
    return {
        f"{prefix}_mean": values.mean().item(),
        f"{prefix}_std": values.std(unbiased=False).item(),
        f"{prefix}_min": values.min().item(),
        f"{prefix}_max": values.max().item(),
    }


def _hidden_norm_stats(hidden):
    if not isinstance(hidden, th.Tensor):
        return {}
    flat = hidden.detach().float().reshape(hidden.shape[0], -1)
    return _batch_stat_dict(flat.norm(dim=1), "hidden_norm")


def _hidden_drift_stats(current, reference, prefix):
    if not isinstance(current, th.Tensor) or not isinstance(reference, th.Tensor):
        return {}
    if current.shape != reference.shape:
        return {}

    current_flat = current.detach().float().reshape(current.shape[0], -1)
    reference_flat = reference.detach().float().reshape(reference.shape[0], -1)
    delta = current_flat - reference_flat
    reference_norm = reference_flat.norm(dim=1).clamp_min(1e-8)
    delta_norm = delta.norm(dim=1)
    relative_l2 = delta_norm / reference_norm
    rms_delta = delta.pow(2).mean(dim=1).sqrt()
    cosine = F.cosine_similarity(current_flat, reference_flat, dim=1, eps=1e-8)

    stats = {}
    stats.update(_batch_stat_dict(cosine, f"{prefix}_cos"))
    stats.update(_batch_stat_dict(relative_l2, f"{prefix}_relative_l2"))
    stats.update(_batch_stat_dict(rms_delta, f"{prefix}_rms_delta"))
    return stats


def _update_hidden_drift_trace(out, full_hidden_drift_trace, prev_hidden_states):
    hidden_drift_records = out.get("hidden_drift_history", [])
    current_hidden_states = out.pop("_hidden_states_for_drift", [])

    if prev_hidden_states is not None:
        for record, current_hidden, previous_hidden in zip(
            hidden_drift_records,
            current_hidden_states,
            prev_hidden_states,
        ):
            record.update(_hidden_drift_stats(current_hidden, previous_hidden, "prev_t"))

    full_hidden_drift_trace.append(hidden_drift_records)
    out["hidden_drift_trace"] = full_hidden_drift_trace
    return [hidden.detach() for hidden in current_hidden_states]


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.
    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL


def _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, warmup_frac):
    betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    warmup_time = int(num_diffusion_timesteps * warmup_frac)
    betas[:warmup_time] = np.linspace(beta_start, beta_end, warmup_time, dtype=np.float64)
    return betas


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    """
    This is the deprecated API for creating beta schedules.
    See get_named_beta_schedule() for the new library of schedules.
    """
    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "warmup10":
        betas = _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, 0.1)
    elif beta_schedule == "warmup50":
        betas = _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, 0.5)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.
    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        return get_beta_schedule(
            "linear",
            beta_start=scale * 0.0001,
            beta_end=scale * 0.02,
            num_diffusion_timesteps=num_diffusion_timesteps,
        )
    elif schedule_name == "squaredcos_cap_v2":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.
    Original ported from this codebase:
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42
    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type
    ):

        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        ) if len(self.posterior_variance) > 1 else np.array([])

        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.
        In other words, sample from q(x_t | x_0).
        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:
            q(x_{t-1} | x_t, x_0)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, model, x, t, t_c_up, t_c_low, clip_denoised=True, denoised_fn=None, model_kwargs=None):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.
        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}

        max_depth = model_kwargs.get("max_recursion_steps", 1)
        outside_recursion_steps = model_kwargs.get("outside_recursion_steps", 1)
        recursion_step_delta = model_kwargs.get("recursion_step_delta", 0.0)
        recursion_step_schedule = model_kwargs.get("recursion_step_schedule", "constant")
        hidden_state_recursion = model_kwargs.get("hidden_state_recursion", False)
        k_schedule = model_kwargs.get("k_schedule", "uniform")
        k_schedule_power = model_kwargs.get("k_schedule_power", 2.0)
        k_schedule_beta_a = model_kwargs.get("k_schedule_beta_a", 2.0)
        k_schedule_beta_b = model_kwargs.get("k_schedule_beta_b", 2.0)

        B, C = x.shape[:2]
        assert t.shape == (B,)

        prev_pred_xstart = None
        prev_hidden = None

        do_analysis = model_kwargs.get("do_hidden_trajectory_analysis", False)
        do_alpha_analysis = model_kwargs.get("do_alpha_analysis", False)
        do_hidden_drift_analysis = model_kwargs.get("do_hidden_drift_analysis", False)
        do_layer_drift_analysis = model_kwargs.get("do_layer_drift_analysis", False)
        hidden_evolution_at_t = []
        alpha_history_at_t = []
        hidden_drift_history_at_t = []
        layer_drift_history_at_t = []
        hidden_states_for_drift = []

        # =========================================================
        #                 RECURSIVE INFERENCE LOOP
        # =========================================================

        # Designate recursion interval
        if t[0] < t_c_low[0] or t[0] > t_c_up[0]:
            max_depth = outside_recursion_steps
        else:
            max_depth = int(timestep_recursion_depths(
                t[:1],
                self.num_timesteps,
                max_depth,
                delta=recursion_step_delta,
                schedule=recursion_step_schedule,
            )[0].item())

        k_values, dk_values = _build_k_split_grid(
            max_depth,
            schedule=k_schedule,
            power=k_schedule_power,
            beta_a=k_schedule_beta_a,
            beta_b=k_schedule_beta_b,
            device=t.device,
        )
        # Transfer the existing grid once, without changing its GPU RNG or values.
        k_host, dk_host = th.stack((k_values, dk_values)).cpu().tolist()

        for recur_step in range(max_depth):
            # Prepare Kwargs for this step
            last_recur = (recur_step == max_depth-1)
            step_kwargs = model_kwargs.copy()
            step_kwargs.pop("max_recursion_steps", None) # Clean up
            step_kwargs.pop("outside_recursion_steps", None)
            step_kwargs.pop("recursion_step_delta", None)
            step_kwargs.pop("recursion_step_schedule", None)
            step_kwargs.pop("cutoff_time_up", None) # Clean up
            step_kwargs.pop("cutoff_time_low", None) # Clean up
            step_kwargs.pop("k_schedule", None)
            step_kwargs.pop("k_schedule_power", None)
            step_kwargs.pop("k_schedule_beta_a", None)
            step_kwargs.pop("k_schedule_beta_b", None)
            step_kwargs.pop("do_hidden_trajectory_analysis", None)
            step_kwargs.pop("do_alpha_analysis", None)
            step_kwargs.pop("do_hidden_drift_analysis", None)
            step_kwargs.pop("do_layer_drift_analysis", None)
            step_kwargs.pop("return_sample_dict", None)

            # step_kwargs["k"] = th.full_like(t, recur_step, dtype=th.long) # Inject k

            # --- NEW 2: Inject continuous ODE variables ---
            k_float = k_host[recur_step]
            dk_float = dk_host[recur_step]
            step_kwargs["k"] = th.full_like(t, k_float, dtype=th.float32) # Notice dtype=float32
            step_kwargs["dk"] = dk_float
            step_kwargs["recur_step_index"] = recur_step
            if do_alpha_analysis:
                step_kwargs["track_recur_alpha"] = True
            if do_layer_drift_analysis:
                step_kwargs["track_layer_drift"] = True
            # ----------------------------------------------

            if recur_step == 0:
                model_input = x
                h_input = None
            else:
                if hidden_state_recursion:
                    # Use original noisy x + Hidden Context
                    model_input = None
                    h_input = prev_hidden # No detach needed in inference
                else:
                    # Token-state recursion through the normal shared blocks.
                    model_input = None
                    h_input = prev_hidden

            step_kwargs.pop("hidden_state_recursion", None) # Clean up
            prev_hidden_for_drift = prev_hidden
            model_output, current_hidden_state = model(model_input, t, **step_kwargs, hidden_state=h_input, last_recur=last_recur)
            if do_alpha_analysis:
                alpha_stats = _last_recur_alpha_stats(model)
                if alpha_stats is not None:
                    t_int = int(t[0].item())
                    alpha_history_at_t.append({
                        "t": t_int,
                        "diffusion_alpha_bar": float(self.alphas_cumprod[t_int]),
                        "recur_step": int(recur_step),
                        "active_depth": int(max_depth),
                        "k": float(k_float),
                        "dk": float(dk_float),
                        **alpha_stats,
                    })
            if do_layer_drift_analysis:
                layer_stats = _last_layer_drift_stats(model) or []
                t_int = int(t[0].item())
                for layer_record in layer_stats:
                    layer_drift_history_at_t.append({
                        "t": t_int,
                        "diffusion_alpha_bar": float(self.alphas_cumprod[t_int]),
                        "recur_step": int(recur_step),
                        "active_depth": int(max_depth),
                        "k": float(k_float),
                        "dk": float(dk_float),
                        **layer_record,
                    })
            if do_hidden_drift_analysis and isinstance(current_hidden_state, th.Tensor):
                t_int = int(t[0].item())
                hidden_drift_record = {
                    "t": t_int,
                    "diffusion_alpha_bar": float(self.alphas_cumprod[t_int]),
                    "recur_step": int(recur_step),
                    "active_depth": int(max_depth),
                    "k": float(k_float),
                    "dk": float(dk_float),
                }
                hidden_drift_record.update(_hidden_norm_stats(current_hidden_state))
                hidden_drift_record.update(
                    _hidden_drift_stats(
                        current_hidden_state,
                        prev_hidden_for_drift,
                        "prev_recur",
                    )
                )
                hidden_drift_history_at_t.append(hidden_drift_record)
                hidden_states_for_drift.append(current_hidden_state.detach())
            if do_analysis:
                hidden_evolution_at_t.append(current_hidden_state)
            prev_hidden = current_hidden_state

            if model_output is not None:

                if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
                    assert model_output.shape == (B, C * 2, *x.shape[2:])
                    model_output, model_var_values = th.split(model_output, C, dim=1)
                    min_log = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
                    max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
                    # The model_var_values is [-1, 1] for [min_var, max_var].
                    frac = (model_var_values + 1) / 2
                    model_log_variance = frac * max_log + (1 - frac) * min_log
                    model_variance = th.exp(model_log_variance)
                else:
                    model_variance, model_log_variance = {
                        # for fixedlarge, we set the initial (log-)variance like so
                        # to get a better decoder log likelihood.
                        ModelVarType.FIXED_LARGE: (
                            np.append(self.posterior_variance[1], self.betas[1:]),
                            np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                        ),
                        ModelVarType.FIXED_SMALL: (
                            self.posterior_variance,
                            self.posterior_log_variance_clipped,
                        ),
                    }[self.model_var_type]
                    model_variance = _extract_into_tensor(model_variance, t, x.shape)
                    model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

                # Calculate x_start from output
                def process_xstart(x_val):
                    if denoised_fn is not None:
                        x_val = denoised_fn(x_val)
                    if clip_denoised:
                        return x_val.clamp(-1, 1)
                    return x_val

                if self.model_mean_type == ModelMeanType.EPSILON:
                    pred_xstart = self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                else:
                    pred_xstart = process_xstart(model_output)
            # except last recursion, we don't predict final pixel values.
            else:
                pred_xstart = None

            prev_pred_xstart = pred_xstart

        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)
        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            "extra": None,  # temporary,
            "hidden_history": hidden_evolution_at_t,
            "alpha_history": alpha_history_at_t,
            "hidden_drift_history": hidden_drift_history_at_t,
            "layer_drift_history": layer_drift_history_at_t,
            "_hidden_states_for_drift": hidden_states_for_drift,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def condition_mean(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        Compute the mean for the previous step, given a function cond_fn that
        computes the gradient of a conditional log probability with respect to
        x. In particular, cond_fn computes grad(log(p(y|x))), and we want to
        condition on y.
        This uses the conditioning strategy from Sohl-Dickstein et al. (2015).
        """
        gradient = cond_fn(x, t, **model_kwargs)
        new_mean = p_mean_var["mean"].float() + p_mean_var["variance"] * gradient.float()
        return new_mean

    def condition_score(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        Compute what the p_mean_variance output would have been, should the
        model's score function be conditioned by cond_fn.
        See condition_mean() for details on cond_fn.
        Unlike condition_mean(), this instead uses the conditioning strategy
        from Song et al (2020).
        """
        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)

        eps = self._predict_eps_from_xstart(x, t, p_mean_var["pred_xstart"])
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(x, t, **model_kwargs)

        out = p_mean_var.copy()
        out["pred_xstart"] = self._predict_xstart_from_eps(x, t, eps)
        out["mean"], _, _ = self.q_posterior_mean_variance(x_start=out["pred_xstart"], x_t=x, t=t)
        return out

    def p_sample(
        self,
        model,
        x,
        t,
        t_c_up,
        t_c_low,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
    ):
        """
        Sample x_{t-1} from the model at the given timestep.
        :param model: the model to sample from.
        :param x: the current tensor at x_{t-1}.
        :param t: the value of t, starting at 0 for the first diffusion step.
        :param clip_denoised: if True, clip the x_start prediction to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - 'sample': a random sample from the model.
                 - 'pred_xstart': a prediction of x_0.
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            t_c_up,
            t_c_low,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        noise = th.randn_like(x)
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        if cond_fn is not None:
            out["mean"] = self.condition_mean(cond_fn, out, x, t, model_kwargs=model_kwargs)
        sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise
        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "alpha_history": out.get("alpha_history", []),
            "hidden_drift_history": out.get("hidden_drift_history", []),
            "layer_drift_history": out.get("layer_drift_history", []),
            "_hidden_states_for_drift": out.get("_hidden_states_for_drift", []),
        }

    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        """
        Generate samples from the model.
        :param model: the model module.
        :param shape: the shape of the samples, (N, C, H, W).
        :param noise: if specified, the noise from the encoder to sample.
                      Should be of the same shape as `shape`.
        :param clip_denoised: if True, clip x_start predictions to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param device: if specified, the device to create the samples on.
                       If not specified, use a model parameter's device.
        :param progress: if True, show a tqdm progress bar.
        :return: a non-differentiable batch of samples.
        """
        final = None
        for sample in self.p_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            final = sample
        if model_kwargs is not None and model_kwargs.get("return_sample_dict", False):
            return final
        return final["sample"]

    def p_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        """
        Generate samples from the model and yield intermediate samples from
        each timestep of diffusion.
        Arguments are the same as p_sample_loop().
        Returns a generator over dicts, where each dict is the return value of
        p_sample().
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]
        t_max = indices[0]
        full_alpha_trace = []
        full_hidden_drift_trace = []
        full_layer_drift_trace = []
        prev_hidden_states_for_drift = None
        do_alpha_analysis = (
            model_kwargs is not None
            and model_kwargs.get("do_alpha_analysis", False)
        )
        do_hidden_drift_analysis = (
            model_kwargs is not None
            and model_kwargs.get("do_hidden_drift_analysis", False)
        )
        do_layer_drift_analysis = (
            model_kwargs is not None
            and model_kwargs.get("do_layer_drift_analysis", False)
        )

        if progress:
            # Lazy import so that we don't depend on tqdm.
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        t_c_up = t_max * model_kwargs.get("cutoff_time_up", 2)
        t_c_low = t_max * model_kwargs.get("cutoff_time_low", -2)

        t_c_up = th.tensor([t_c_up] * shape[0], device=device)
        t_c_low = th.tensor([t_c_low] * shape[0], device=device)

        for i in indices:
            t = th.tensor([i] * shape[0], device=device)
            with th.no_grad():
                out = self.p_sample(
                    model,
                    img,
                    t,
                    t_c_up,
                    t_c_low,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                )
                if do_alpha_analysis:
                    full_alpha_trace.append(out.get("alpha_history", []))
                    out["alpha_trace"] = full_alpha_trace
                if do_hidden_drift_analysis:
                    prev_hidden_states_for_drift = _update_hidden_drift_trace(
                        out,
                        full_hidden_drift_trace,
                        prev_hidden_states_for_drift,
                    )
                if do_layer_drift_analysis:
                    full_layer_drift_trace.append(out.get("layer_drift_history", []))
                    out["layer_drift_trace"] = full_layer_drift_trace
                yield out
                img = out["sample"]

    def ddim_sample(
        self,
        model,
        x,
        t,
        t_c_up,
        t_c_low,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t-1} from the model using DDIM.
        Same usage as p_sample().
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            t_c_up,
            t_c_low,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (
            eta
            * th.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * th.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        # Equation 12.
        noise = th.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * th.sqrt(alpha_bar_prev)
            + th.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        sample = mean_pred + nonzero_mask * sigma * noise
        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "hidden_history": out["hidden_history"],
            "alpha_history": out.get("alpha_history", []),
            "hidden_drift_history": out.get("hidden_drift_history", []),
            "layer_drift_history": out.get("layer_drift_history", []),
            "_hidden_states_for_drift": out.get("_hidden_states_for_drift", []),
        }

    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t+1} from the model using DDIM reverse ODE.
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)
        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_xstart"]
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape)
        alpha_bar_next = _extract_into_tensor(self.alphas_cumprod_next, t, x.shape)

        # Equation 12. reversed
        mean_pred = out["pred_xstart"] * th.sqrt(alpha_bar_next) + th.sqrt(1 - alpha_bar_next) * eps

        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"]}

    def ddim_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Generate samples from the model using DDIM.
        Same usage as p_sample_loop().
        """

        final = None
        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):
            final = sample

        return final

    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        Use DDIM to sample from the model and yield intermediate samples from
        each timestep of DDIM.
        Same usage as p_sample_loop_progressive().
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]
        t_max = indices[0]
        if progress:
            # Lazy import so that we don't depend on tqdm.
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        t_c_up = t_max * model_kwargs.get("cutoff_time_up", 2)
        t_c_low = t_max * model_kwargs.get("cutoff_time_low", -2)

        t_c_up = th.tensor([t_c_up] * shape[0], device=device)
        t_c_low = th.tensor([t_c_low] * shape[0], device=device)

        full_hidden_trajectory = []
        full_alpha_trace = []
        full_hidden_drift_trace = []
        full_layer_drift_trace = []
        prev_hidden_states_for_drift = None

        do_hidden_trajectory_analysis = model_kwargs.get("do_hidden_trajectory_analysis", False)
        do_alpha_analysis = model_kwargs.get("do_alpha_analysis", False)
        do_hidden_drift_analysis = model_kwargs.get("do_hidden_drift_analysis", False)
        do_layer_drift_analysis = model_kwargs.get("do_layer_drift_analysis", False)

        for i in indices:
            t = th.tensor([i] * shape[0], device=device)
            with th.no_grad():
                out = self.ddim_sample(
                    model,
                    img,
                    t,
                    t_c_up,
                    t_c_low,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
                if do_hidden_trajectory_analysis:
                    full_hidden_trajectory.append(out["hidden_history"])
                    out["full_trajectory"] = full_hidden_trajectory
                if do_alpha_analysis:
                    full_alpha_trace.append(out.get("alpha_history", []))
                    out["alpha_trace"] = full_alpha_trace
                if do_hidden_drift_analysis:
                    prev_hidden_states_for_drift = _update_hidden_drift_trace(
                        out,
                        full_hidden_drift_trace,
                        prev_hidden_states_for_drift,
                    )
                if do_layer_drift_analysis:
                    full_layer_drift_trace.append(out.get("layer_drift_history", []))
                    out["layer_drift_trace"] = full_layer_drift_trace

                yield out
                img = out["sample"]

    def _vb_terms_bpd(
            self, model, x_start, x_t, t, clip_denoised=True, model_kwargs=None
    ):
        """
        Get a term for the variational lower-bound.
        The resulting units are bits (rather than nats, as one might expect).
        This allows for comparison to other papers.
        :return: a dict with the following keys:
                 - 'output': a shape [N] tensor of NLLs or KLs.
                 - 'pred_xstart': the x_0 predictions.
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )
        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        # At the first timestep return the decoder NLL,
        # otherwise return KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t))
        output = th.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_xstart": out["pred_xstart"]}

    def training_losses(
        self,
        model,
        x_start,
        t,
        model_kwargs=None,
        noise=None,
        consistency_teacher_model=None,
    ):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = th.randn_like(x_start)

        recursive_weight = model_kwargs.get("recursive_weight", 1.0)
        stochastic_depth = model_kwargs.get("stochastic_depth", False)
        max_depth = model_kwargs.get("max_recursion_steps", 1)
        recursion_step_delta = model_kwargs.get("recursion_step_delta", 0.0)
        recursion_step_schedule = model_kwargs.get("recursion_step_schedule", "constant")
        k_schedule = model_kwargs.get("k_schedule", "random_uniform")
        k_schedule_power = model_kwargs.get("k_schedule_power", 2.0)
        k_schedule_beta_a = model_kwargs.get("k_schedule_beta_a", 2.0)
        k_schedule_beta_b = model_kwargs.get("k_schedule_beta_b", 2.0)
        hidden_state_recursion = model_kwargs.get(
            "hidden_state_recursion",
            getattr(model, "hidden_state_recursion", False)
        )

        lambda_distill = model_kwargs.get("lambda_distill", 0.05)
        distill_hidden = model_kwargs.get("distill_hidden", True)
        recursion_consistency_weight = float(model_kwargs.get("recursion_consistency_weight", 0.0))
        recursion_consistency_samples = int(model_kwargs.get("recursion_consistency_samples", 1))
        recursion_consistency_loss_type = model_kwargs.get("recursion_consistency_loss", "mse")
        recursion_consistency_teacher = str(
            model_kwargs.get("recursion_consistency_teacher", "student")
        ).strip().lower()
        recursion_consistency_detach_target = model_kwargs.get(
            "recursion_consistency_detach_target", True
        )
        recursion_consistency_detach_input = model_kwargs.get(
            "recursion_consistency_detach_input", True
        )
        recursion_consistency_fixed_dropout = model_kwargs.get(
            "recursion_consistency_fixed_dropout", True
        )
        recursion_consistency_clip = float(model_kwargs.get("recursion_consistency_clip", 0.0))
        # detach_between_recursions = model_kwargs.get("detach_between_recursions", False)

        # No device reduction is needed for a constant, exactly representable depth.
        if (
            type(max_depth) is int and 1 <= max_depth <= 1024
            and isinstance(recursion_step_delta, (int, float))
            and (
                _normalize_recursion_step_schedule(recursion_step_schedule) in {"constant", "none"}
                or float(recursion_step_delta) == 0.0
            )
        ):
            scheduled_depth = max_depth
        else:
            scheduled_depths = timestep_recursion_depths(
                t,
                self.num_timesteps,
                max_depth,
                delta=recursion_step_delta,
                schedule=recursion_step_schedule,
            )
            scheduled_depth = int(scheduled_depths.to(dtype=th.float32).mean().round().clamp(min=1).item())

        # # STOCHASTIC DEPTH
        if scheduled_depth > 1 and stochastic_depth:
            current_batch_depth = random.randint(1, scheduled_depth)
        else:
            current_batch_depth = scheduled_depth

        k_values, dk_values = _build_k_split_grid(
            current_batch_depth,
            schedule=k_schedule,
            power=k_schedule_power,
            beta_a=k_schedule_beta_a,
            beta_b=k_schedule_beta_b,
            device=x_start.device,
        )
        k_host, dk_host = th.stack((k_values, dk_values)).cpu().tolist()

        x_t = self.q_sample(x_start, t, noise=noise)

        prev_pred_x0 = None
        prev_hidden = None
        recurrent_hidden_states = []
        phase_losses = {}

        student_hidden = None
        teacher_hidden = None

        final_loss = None
        total_loss = 0.0

        weights = [math.exp(k / max_depth) for k in range(current_batch_depth)]
        weight_sum = sum(weights)

        # ==============================================================
        #                  GENERALIZED RECURSIVE LOOP
        # ==============================================================
        for recur_step in range(current_batch_depth):
            current_kwargs = _strip_recursion_training_kwargs(model_kwargs)
            current_kwargs["k"] = th.full_like(t, recur_step, dtype=th.long)

            # --- NEW CONTINUOUS ODE EXTRACTION ---
            # Extract the random continuous k and step size (dk) for this loop iteration
            k_float = k_host[recur_step]
            dk_float = dk_host[recur_step]

            # Feed the continuous floats into the kwargs (Notice dtype is float32 now!)
            current_kwargs["k"] = th.full_like(t, k_float, dtype=th.float32)
            current_kwargs["dk"] = dk_float
            current_kwargs["recur_step_index"] = recur_step
            # -------------------------------------

            if recur_step == 0:
                model_input = x_t
                h_input = None
            else:
                # jitter = th.randn_like(clean_prev) * 0.05
                # model_input = clean_prev + jitter
                if hidden_state_recursion:
                    model_input, h_input = None, prev_hidden
                else:
                    model_input, h_input = None, prev_hidden

            last_recur = (recur_step == current_batch_depth - 1)
            model_output, current_hidden = model(model_input, t, **current_kwargs, hidden_state=h_input, last_recur=last_recur)

            if distill_hidden:
                if recur_step == 0:
                    student_hidden = current_hidden
                if recur_step == 1:
                    teacher_hidden = current_hidden.detach()

            # === MODE: DENOISER (Predicting Noise/Epsilon) ===
            if model_output is None:    # use this when track phase_loss or combined loss
                phase_losses[f"loss_k{recur_step}"] = 0.0
                step_loss = 0.0
                total_loss = total_loss + weights[recur_step] * step_loss
            else:
                assert last_recur == True, 'model output should be calculated only in the last recursion!'
                target = {
                    ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(x_start=x_start, x_t=x_t, t=t)[0],
                    ModelMeanType.START_X: x_start,
                    ModelMeanType.EPSILON: noise,
                    }[self.model_mean_type]
                step_loss = mean_flat((target - model_output) ** 2)
                phase_losses[f"loss_k{recur_step}"] = step_loss.mean().item()
                final_loss = step_loss

                if self.model_mean_type == ModelMeanType.EPSILON:
                    prev_pred_x0 = self._predict_xstart_from_eps(x_t, t, model_output)
                else:
                    prev_pred_x0 = model_output

            prev_hidden = current_hidden
            if hidden_state_recursion:
                recurrent_hidden_states.append(current_hidden)

        # final_training_loss = total_loss / weight_sum

        distill_loss_hidden = th.zeros_like(final_loss)
        if (
            distill_hidden
            and student_hidden is not None
            and teacher_hidden is not None
            and current_batch_depth > 1
        ):
            student_h = F.normalize(student_hidden, dim=-1)
            teacher_h = F.normalize(teacher_hidden, dim=-1)
            cos_sim = (student_h * teacher_h).sum(dim=-1)
            distill_loss_hidden = mean_flat(1.0 - cos_sim)
            distill_loss_hidden = _reduce_stream_loss_to_batch(
                distill_loss_hidden, final_loss.shape[0]
            )

        recursion_consistency_loss = th.zeros_like(final_loss)
        if (
            recursion_consistency_weight > 0.0
            and hidden_state_recursion
            and current_batch_depth > 1
            and len(recurrent_hidden_states) >= current_batch_depth
        ):
            candidate_steps = list(range(1, current_batch_depth))
            if recursion_consistency_samples > 0 and recursion_consistency_samples < len(candidate_steps):
                candidate_steps = random.sample(candidate_steps, recursion_consistency_samples)

            consistency_terms = []
            if recursion_consistency_teacher not in {"student", "ema"}:
                raise ValueError(
                    "recursion_consistency_teacher must be one of: student, ema."
                )
            use_ema_teacher = recursion_consistency_teacher == "ema"
            if use_ema_teacher and consistency_teacher_model is None:
                raise ValueError(
                    "recursion_consistency_teacher='ema' requires consistency_teacher_model."
                )
            target_model = consistency_teacher_model if use_ema_teacher else model
            detach_target = recursion_consistency_detach_target or use_ema_teacher

            base_consistency_kwargs = _strip_recursion_training_kwargs(model_kwargs)
            labels = base_consistency_kwargs.get("y")
            if recursion_consistency_fixed_dropout and isinstance(labels, th.Tensor):
                force_drop_ids = _sample_force_drop_ids(model, labels)
                if force_drop_ids is not None:
                    base_consistency_kwargs["force_drop_ids"] = force_drop_ids

            for recur_step in candidate_steps:
                h_start = recurrent_hidden_states[recur_step - 1]
                if recursion_consistency_detach_input:
                    h_start = h_start.detach()

                k_float = k_host[recur_step]
                dk_float = dk_host[recur_step]
                half_dk = 0.5 * dk_float

                coarse_kwargs = base_consistency_kwargs.copy()
                coarse_kwargs["k"] = th.full_like(t, k_float, dtype=th.float32)
                coarse_kwargs["dk"] = dk_float
                _, coarse_hidden = model(
                    None,
                    t,
                    **coarse_kwargs,
                    hidden_state=h_start,
                    last_recur=False,
                )

                fine_kwargs = base_consistency_kwargs.copy()
                fine_kwargs["k"] = th.full_like(t, k_float, dtype=th.float32)
                fine_kwargs["dk"] = half_dk

                fine_next_kwargs = base_consistency_kwargs.copy()
                fine_next_kwargs["k"] = th.full_like(t, k_float + half_dk, dtype=th.float32)
                fine_next_kwargs["dk"] = half_dk

                if detach_target:
                    with th.no_grad():
                        _, mid_hidden = target_model(
                            None,
                            t,
                            **fine_kwargs,
                            hidden_state=h_start,
                            last_recur=False,
                        )
                        _, fine_hidden = target_model(
                            None,
                            t,
                            **fine_next_kwargs,
                            hidden_state=mid_hidden,
                            last_recur=False,
                        )
                    fine_hidden = fine_hidden.detach()
                else:
                    _, mid_hidden = target_model(
                        None,
                        t,
                        **fine_kwargs,
                        hidden_state=h_start,
                        last_recur=False,
                    )
                    _, fine_hidden = target_model(
                        None,
                        t,
                        **fine_next_kwargs,
                        hidden_state=mid_hidden,
                        last_recur=False,
                    )

                consistency_terms.append(
                    _hidden_consistency_distance(
                        coarse_hidden,
                        fine_hidden,
                        recursion_consistency_loss_type,
                    )
                )

            if consistency_terms:
                recursion_consistency_loss = th.stack(consistency_terms, dim=0).mean(dim=0)
                recursion_consistency_loss = _reduce_stream_loss_to_batch(
                    recursion_consistency_loss, final_loss.shape[0]
                )
                if recursion_consistency_clip > 0.0:
                    recursion_consistency_loss = recursion_consistency_loss.clamp(max=recursion_consistency_clip)

        loss = (
            final_loss
            + lambda_distill * distill_loss_hidden
            + recursion_consistency_weight * recursion_consistency_loss
        )

        return {
            "loss": loss,
            "final_loss": final_loss.detach(),
            "distill_loss_hidden": distill_loss_hidden.detach(),
            "recursion_consistency_loss": recursion_consistency_loss.detach(),
            "phase_losses": phase_losses,
        }

    def _prior_bpd(self, x_start):
        """
        Get the prior KL term for the variational lower-bound, measured in
        bits-per-dim.
        This term can't be optimized, as it only depends on the encoder.
        :param x_start: the [N x C x ...] tensor of inputs.
        :return: a batch of [N] KL values (in bits), one per batch element.
        """
        batch_size = x_start.shape[0]
        t = th.tensor([self.num_timesteps - 1] * batch_size, device=x_start.device)
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(
            mean1=qt_mean, logvar1=qt_log_variance, mean2=0.0, logvar2=0.0
        )
        return mean_flat(kl_prior) / np.log(2.0)

    def calc_bpd_loop(self, model, x_start, clip_denoised=True, model_kwargs=None):
        """
        Compute the entire variational lower-bound, measured in bits-per-dim,
        as well as other related quantities.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param clip_denoised: if True, clip denoised samples.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - total_bpd: the total variational lower-bound, per batch element.
                 - prior_bpd: the prior term in the lower-bound.
                 - vb: an [N x T] tensor of terms in the lower-bound.
                 - xstart_mse: an [N x T] tensor of x_0 MSEs for each timestep.
                 - mse: an [N x T] tensor of epsilon MSEs for each timestep.
        """
        device = x_start.device
        batch_size = x_start.shape[0]

        vb = []
        xstart_mse = []
        mse = []
        for t in list(range(self.num_timesteps))[::-1]:
            t_batch = th.tensor([t] * batch_size, device=device)
            noise = th.randn_like(x_start)
            x_t = self.q_sample(x_start=x_start, t=t_batch, noise=noise)
            # Calculate VLB term at the current timestep
            with th.no_grad():
                out = self._vb_terms_bpd(
                    model,
                    x_start=x_start,
                    x_t=x_t,
                    t=t_batch,
                    clip_denoised=clip_denoised,
                    model_kwargs=model_kwargs,
                )
            vb.append(out["output"])
            xstart_mse.append(mean_flat((out["pred_xstart"] - x_start) ** 2))
            eps = self._predict_eps_from_xstart(x_t, t_batch, out["pred_xstart"])
            mse.append(mean_flat((eps - noise) ** 2))

        vb = th.stack(vb, dim=1)
        xstart_mse = th.stack(xstart_mse, dim=1)
        mse = th.stack(mse, dim=1)

        prior_bpd = self._prior_bpd(x_start)
        total_bpd = vb.sum(dim=1) + prior_bpd
        return {
            "total_bpd": total_bpd,
            "prior_bpd": prior_bpd,
            "vb": vb,
            "xstart_mse": xstart_mse,
            "mse": mse,
        }


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res + th.zeros(broadcast_shape, device=timesteps.device)
