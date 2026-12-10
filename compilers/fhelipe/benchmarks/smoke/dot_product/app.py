"""dot_product in Fhelipe's tensor DSL: a 1 x 8 plaintext matrix times an encrypted vector."""

import sys
from pathlib import Path

import tensorfhe as tfhe
import tensorfhe.app.actions as act
from tensorfhe.lib import mul_mv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdb_actions import spec_actions  # noqa: E402


class DotProduct(tfhe.App):
    actions = {*act.base_actions, *spec_actions("dot_product", {"w.weight": (1, 8)})}

    def __init__(self, **kwargs):
        x = tfhe.secret_in(tfhe.stdin, (8,)).enc()
        y = mul_mv(tfhe.public_in("w.weight", (1, 8)), x)
        super().__init__(out=y)


if __name__ == "__main__":
    DotProduct.main()
