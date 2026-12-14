# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""AIC and both physical AIV lanes execute two stages in one mixed task."""

import pypto.language as pl
import pytest
import torch
from harness import st

BLOCKS = 2
ROWS = COLS = 32
STAGES = 2
SLOTS = 1
SLOT_BYTES = ROWS * COLS * 4
FIFO_BYTES = SLOTS * SLOT_BYTES
WORKSPACE_WORDS = 16


@pl.jit.incore(level=pl.Level.AIC)
def cube(
    a: pl.Tensor[[BLOCKS * STAGES * ROWS, COLS], pl.BF16],
    b: pl.Tensor[[COLS, COLS], pl.BF16],
    cube_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    mix_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
):
    peer = pl.import_peer_buffer(name="stages", peer_func="vector")
    pl.aic_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=SLOTS, c2v_consumer_buf=peer)
    cluster = pl.tile.get_block_idx()
    rhs = pl.load(b, [0, 0], [COLS, COLS], target_memory=pl.Mem.Mat)
    right = pl.move(rhs, target_memory=pl.Mem.Right)
    for stage in pl.range(STAGES):
        row = (cluster * STAGES + stage) * ROWS
        lhs = pl.load(a, [row, 0], [ROWS, COLS], target_memory=pl.Mem.Mat)
        left = pl.move(lhs, target_memory=pl.Mem.Left)
        product = pl.matmul(left, right)
        pl.tpush_to_aiv(product, split=0)
        pl.system.wait_intra_block(6, pipe=pl.PipeType.MTE1)
        pl.system.syncall(
            core_type=pl.KernelType.AIC, mode=pl.SyncAllMode.SOFT, gm_workspace=cube_sync, used_cores=BLOCKS
        )
        pl.system.syncall(
            core_type=pl.KernelType.MIX,
            mode=pl.SyncAllMode.SOFT,
            gm_workspace=mix_sync,
            used_cores=pl.const(3 * BLOCKS, pl.INT32),
        )


@pl.jit.incore(level=pl.Level.AIV)
def vector(
    aux: pl.Tensor[[BLOCKS * ROWS, COLS], pl.FP32],
    vec_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    mix_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    out: pl.Out[pl.Tensor[[BLOCKS * STAGES * 2 * ROWS, COLS], pl.FP32]],
):
    fifo = pl.reserve_buffer(name="stages", size=FIFO_BYTES)
    pl.aiv_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=SLOTS, c2v_consumer_buf=fifo)
    cluster = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    for stage in pl.range(STAGES):
        # AIV0 consumes a full Cube tile. AIV1 runs a separate input pipeline
        # and never pops the unsplit FIFO. Each role owns disjoint output rows.
        row = ((cluster * STAGES + stage) * 2 + lane) * ROWS
        if lane == 0:
            product = pl.tpop_from_aic(shape=[ROWS, COLS], dtype=pl.FP32, split=0)
            epilogue = pl.add(product, 1.0)
            if stage != 0:
                previous = pl.load(out, [row - 2 * ROWS, 0], [ROWS, COLS])
                prepared_by_aiv1 = pl.load(out, [row - ROWS, 0], [ROWS, COLS])
                epilogue = pl.add(pl.add(epilogue, previous), prepared_by_aiv1)
            out = pl.store(epilogue, [row, 0], out)
            pl.tfree_to_aic(product)
            pl.system.set_intra_block(6, pipe=pl.PipeType.MTE3)
        else:
            if stage == 0:
                prepared = pl.load(aux, [cluster * ROWS, 0], [ROWS, COLS])
            else:
                prepared = pl.load(out, [row - 2 * ROWS, 0], [ROWS, COLS])
            out = pl.store(pl.mul(prepared, 2.0), [row, 0], out)
        # The same participant set revisits its own counter at each stage.
        pl.system.syncall(
            core_type=pl.KernelType.AIV,
            mode=pl.SyncAllMode.SOFT,
            gm_workspace=vec_sync,
            used_cores=pl.const(2 * BLOCKS, pl.INT32),
        )
        pl.system.syncall(
            core_type=pl.KernelType.MIX,
            mode=pl.SyncAllMode.SOFT,
            gm_workspace=mix_sync,
            used_cores=pl.const(3 * BLOCKS, pl.INT32),
        )


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def mixed(
    a: pl.Tensor[[BLOCKS * STAGES * ROWS, COLS], pl.BF16],
    b: pl.Tensor[[COLS, COLS], pl.BF16],
    aux: pl.Tensor[[BLOCKS * ROWS, COLS], pl.FP32],
    cube_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    vec_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    mix_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    out: pl.Out[pl.Tensor[[BLOCKS * STAGES * 2 * ROWS, COLS], pl.FP32]],
):
    cube(a, b, cube_sync, mix_sync)
    vector(aux, vec_sync, mix_sync, out)


@pl.jit
def run_stages(
    a: pl.Tensor[[BLOCKS * STAGES * ROWS, COLS], pl.BF16],
    b: pl.Tensor[[COLS, COLS], pl.BF16],
    aux: pl.Tensor[[BLOCKS * ROWS, COLS], pl.FP32],
    cube_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    vec_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    mix_sync: pl.InOut[pl.Tensor[[WORKSPACE_WORDS], pl.INT32]],
    out: pl.Out[pl.Tensor[[BLOCKS * STAGES * 2 * ROWS, COLS], pl.FP32]],
):
    with pl.spmd(BLOCKS, sync_start=True):
        mixed(a, b, aux, cube_sync, vec_sync, mix_sync, out)


def _inputs() -> dict[str, torch.Tensor]:
    return {
        "a": (torch.arange(BLOCKS * STAGES * ROWS * COLS).reshape(-1, COLS) % 19).to(torch.bfloat16),
        "b": (torch.arange(COLS * COLS).reshape(COLS, COLS) % 7).to(torch.bfloat16),
        "aux": torch.arange(BLOCKS * ROWS * COLS, dtype=torch.float32).reshape(-1, COLS),
        "cube_sync": torch.zeros(WORKSPACE_WORDS, dtype=torch.int32),
        "vec_sync": torch.zeros(WORKSPACE_WORDS, dtype=torch.int32),
        "mix_sync": torch.zeros(WORKSPACE_WORDS, dtype=torch.int32),
    }


def _golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    gemms = (tensors["a"].float() @ tensors["b"].float()).reshape(BLOCKS, STAGES, ROWS, COLS)
    first = gemms[:, 0] + 1
    aux = tensors["aux"].reshape(BLOCKS, ROWS, COLS)
    second = gemms[:, 1] + 1 + first + aux * 2
    counters = {}
    for workspace, participants in (("cube_sync", 1), ("vec_sync", 2), ("mix_sync", 3)):
        counter = torch.zeros(WORKSPACE_WORDS, dtype=torch.int32)
        counter[0] = STAGES * BLOCKS * participants
        counters[workspace] = counter
    return {
        "out": torch.stack((first, aux * 2, second, aux * 4), dim=1).reshape(-1, COLS),
        **counters,
    }


@pytest.mark.platforms("a5")
@pytest.mark.dfx(swimlane=True)
@st.cases(st.case(run_stages, inputs=_inputs, golden=_golden, rtol=0, atol=0))
def test_core_group_roles(case_run):
    case_run.assert_passed()
    records = case_run.swimlane()["tasks"]
    # One logical task has a record for each of its cluster/core subslots.
    # HBG uses a single task-ID namespace. Ring-buffer execution is per ring.
    assert len({(record.get("ring_id"), record["task_id"]) for record in records}) == 1
