"""Factory for the per-attack GAN wrappers."""

from .badsfl_gan import BadSflGAN
from .ghost_duald_gan import GhostDualD_GAN
from .pisba_gan import PisbaGAN


def create_gan(hlpr, mal_client_id=None):
    attack_type = hlpr.params.attack_type
    if attack_type == "pisba":
        return PisbaGAN(hlpr, mal_client_id=mal_client_id)
    if attack_type == "badsfl":
        return BadSflGAN(hlpr, mal_client_id=mal_client_id)
    # Default to GhostDualD_GAN for basic, ghost, ghost_GM_GAN, ghost_GM_GAN_wancpt
    return GhostDualD_GAN(hlpr, mal_client_id=mal_client_id)
