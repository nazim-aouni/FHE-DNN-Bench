"""tiny_mlp in Fhelipe's tensor DSL (16 -> 8 -> 4, x^2 activation).

Style follows frontend/fheapps/base/fc.py and lola/base_mnist.py at the pinned commit.
"""

import sys
from pathlib import Path

import tensorfhe as tfhe
import tensorfhe.app.actions as act
from tensorfhe.lib import mul_mv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdb_actions import spec_actions  # noqa: E402


class TinyMlp(tfhe.App):
    actions = {*act.base_actions, *spec_actions("tiny_mlp")}

    def __init__(self, **kwargs):
        x = tfhe.secret_in(tfhe.stdin, (16,)).enc()
        h = mul_mv(tfhe.public_in("fc1.weight", (8, 16)), x) + tfhe.public_in("fc1.bias", (8,))
        h = h * h
        y = mul_mv(tfhe.public_in("fc2.weight", (4, 8)), h) + tfhe.public_in("fc2.bias", (4,))
        super().__init__(out=y)


if __name__ == "__main__":
    TinyMlp.main()
