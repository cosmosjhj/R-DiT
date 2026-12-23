"""Frozen Stable Diffusion autoencoder shared by extraction and sampling."""


def load_sdvae(device, model_id, revision):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(
        model_id, revision=revision, use_safetensors=True, low_cpu_mem_usage=False
    )
    return vae.to(device).requires_grad_(False).eval()
