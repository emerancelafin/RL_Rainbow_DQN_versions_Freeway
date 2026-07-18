"""
Fonctions de récompense (reward) pour l'agent.

On conserve la même signature (is_crash, game_reward, coord_variation)
pour toutes les fonctions afin de pouvoir les appeler de manière
générique (ex: via une liste de callbacks), même si certains
paramètres ne sont pas utilisés par toutes les versions.
"""

CRASH_PENALTY = -100
END_COORD = -100  # seuil de coord_variation quand on arrive à la fin de la route et qu'on est repropulsé au départ


def instant_reward1(is_crash: bool, game_reward: float, coord_variation: float) -> float:
    """Reward V1 : pénalité fixe en cas de crash, sinon proportionnelle."""
    if is_crash:
        return CRASH_PENALTY
    if coord_variation < END_COORD:
        return 100 * game_reward
    # On encourage l'avancement
    return 2 * coord_variation


def instant_reward2(is_crash: bool, game_reward: float, coord_variation: float) -> float:
    """Reward V2 : récompense discrète selon le signe de coord_variation."""
    if is_crash:
        return CRASH_PENALTY
    if coord_variation < END_COORD:
        return 100

    if coord_variation > 0:
        return 5
    if coord_variation == 0:
        return 1
    return -10


def instant_reward3(is_crash: bool, game_reward: float, coord_variation: float) -> float:
    """Reward simpliste : le joueur est encouragé à avancer."""
    if coord_variation > 0:
        return 0.5
    if coord_variation == 0:
        return -0.01
    return 0