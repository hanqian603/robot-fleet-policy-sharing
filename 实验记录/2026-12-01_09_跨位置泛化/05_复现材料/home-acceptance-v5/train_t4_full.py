"""Use the historical trainer with a preregistered six-seed T4 development screen."""
from pathlib import Path
import sys


SCREEN_SEEDS = range(65440, 65446)
FULL_DEVELOPMENT_SEEDS = range(65440, 65460)
HOLDOUT_SEEDS = range(65740, 65760)
FORMAL_SEEDS = range(64000, 64008)


def can_qualify(screen):
    """Two failures per layout are allowed over the full twenty-seed census."""
    return all(len(screen[layout]) == len(SCREEN_SEEDS)
               and sum(not row["success"] for row in screen[layout]) <= 2
               for layout in ("moving_table", "fixed_table"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "home-acceptance"))
    import adapt_home_expert as trainer

    trainer.DEVELOPMENT_SEEDS = {4: SCREEN_SEEDS}
    trainer.main()
