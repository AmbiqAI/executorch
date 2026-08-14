# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.cortex_m.passes.convert_to_cortex_m_pass import (
    ConvertToCortexMPass,
)


def test_regular_convolution_kernel_sum() -> None:
    weights = torch.tensor(
        [
            [[[1, -2], [3, 4]]],
            [[[-5, 6], [7, -8]]],
        ],
        dtype=torch.int8,
    )
    bias = torch.tensor([11, -13], dtype=torch.int32)

    actual = ConvertToCortexMPass._compute_convolution_kernel_sum(
        weights, bias, input_offset=-3, output_channel_dim=0
    )

    assert torch.equal(actual, torch.tensor([-7, -13], dtype=torch.int32))


def test_depthwise_convolution_kernel_sum() -> None:
    weights = torch.tensor(
        [
            [
                [[1, 2, 3], [4, 5, 6]],
                [[-1, -2, -3], [7, 8, 9]],
            ]
        ],
        dtype=torch.int8,
    )

    actual = ConvertToCortexMPass._compute_convolution_kernel_sum(
        weights, bias=None, input_offset=2, output_channel_dim=3
    )
    assert torch.equal(actual, torch.tensor([22, 26, 30], dtype=torch.int32))
