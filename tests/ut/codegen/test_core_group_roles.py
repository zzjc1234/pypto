# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, ir


@pl.jit
def inline_group(
    a: pl.Tensor[[32, 32], pl.BF16],
    b: pl.Tensor[[32, 32], pl.BF16],
    aux: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[36 * 64, 32], pl.FP32]],
):
    width = pl.system.available_cluster_count()
    for cluster in pl.spmd(width, sync_start=True):
        lane = pl.tile.get_subblock_idx()
        for stage in pl.range(2):
            lhs = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            left = pl.move(lhs, target_memory=pl.Mem.Left)
            right = pl.move(rhs, target_memory=pl.Mem.Right)
            product = pl.matmul(left, right)
            pl.tpush_to_aiv(product, split=0)
            if lane == 0:
                tile = pl.tpop_from_aic(shape=[32, 32], dtype=pl.FP32, split=0)
                out = pl.store(pl.add(tile, 1.0), [cluster * 64, 0], out)
                pl.tfree_to_aic(tile)
                pl.system.sync_set(6, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
            else:
                v = pl.load(aux, [0, 0], [32, 32])
                out = pl.store(pl.mul(v, 2.0), [cluster * 64 + 32, 0], out)
            pl.system.sync_wait(6, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.MIX)
    return out


def test_inline_group_dispatch_and_stage_sync(tmp_path: Path):
    ir.compile(
        inline_group.specialize(), output_dir=str(tmp_path), backend_type=backend.BackendType.Ascend950
    )
    orch = (tmp_path / "orchestration" / "inline_group.cpp").read_text()
    assert orch.count("rt_submit_task(") == 1
    assert re.search(r"MixedKernels mixed_0 = \{\d+, (\d+), \1\};", orch)
    [pto] = (tmp_path / "ptoas").glob("*.pto")
    _, cube, vector = pto.read_text().split("func.func @")
    core_type = r"core_type = #pto.sync_core_type<(\w+)>"
    assert re.findall(core_type, cube) == ["aic_only", "mix"]
    assert re.findall(core_type, vector) == ["aiv_only", "mix"]
    assert "pto.sync.wait <PIPE_MTE2>" in cube
    assert "pto.sync.set <PIPE_MTE3>" in vector and "ffts_mode = 2 : i32" in vector
    [wrapper] = (tmp_path / "kernels" / "aiv").glob("*.cpp")
    assert "get_sub_block_id(args)" in wrapper.read_text()


@pl.jit.incore(level=pl.Level.AIC)
def cube_only(a: pl.Tensor[[32, 32], pl.BF16], out: pl.Out[pl.Tensor[[96, 32], pl.FP32]]):
    lhs = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
    left = pl.move(lhs, target_memory=pl.Mem.Left)
    right = pl.move(lhs, target_memory=pl.Mem.Right)
    product = pl.matmul(left, right)
    return pl.store(product, [0, 0], out)


@pl.jit.incore(level=pl.Level.AIV)
def vector_only(out: pl.Out[pl.Tensor[[96, 32], pl.FP32]]):
    lane = pl.tile.get_subblock_idx()
    if lane == 0:
        v = pl.tile.full([32, 32], pl.FP32, 3.0)
        out = pl.store(v, [32, 0], out)
    else:
        other = pl.tile.full([32, 32], pl.FP32, 5.0)
        out = pl.store(other, [64, 0], out)
    return out


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def explicit_core_group(a: pl.Tensor[[32, 32], pl.BF16], out: pl.Out[pl.Tensor[[96, 32], pl.FP32]]):
    written = cube_only(a, out)
    return vector_only(written)


@pytest.mark.parametrize("sync_start", [False, True])
def test_explicit_group_keeps_both_lanes(tmp_path: Path, sync_start: bool):
    # The group ABI normalization also covers peers with distinct signatures.
    @pl.jit
    def main(a: pl.Tensor[[32, 32], pl.BF16], out: pl.Out[pl.Tensor[[96, 32], pl.FP32]]):
        with pl.spmd(1, sync_start=sync_start):
            out = explicit_core_group(a, out)
        return out

    ir.compile(main.specialize(), output_dir=str(tmp_path), backend_type=backend.BackendType.Ascend950)
    orch = (tmp_path / "orchestration" / "main.cpp").read_text()
    assert orch.count("rt_submit_task(") == 1
    assert re.search(r"MixedKernels mixed_0 = \{\d+, (\d+), \1\};", orch)
