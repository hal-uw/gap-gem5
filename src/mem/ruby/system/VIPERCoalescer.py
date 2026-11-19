# Copyright (c) 2015 Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from this
# software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from m5.objects.GPUCoalescer import *
from m5.params import *
from m5.proxy import *


class VIPERCoalescer(RubyGPUCoalescer):
    type = "VIPERCoalescer"
    cxx_class = "gem5::ruby::VIPERCoalescer"
    cxx_header = "mem/ruby/system/VIPERCoalescer.hh"

    max_inv_per_cycle = Param.Int(32, "max invalidations per cycle")
    max_wb_per_cycle = Param.Int(32, "max writebacks per cycle")
    atomic_lane_grouping = Param.Bool(
        False,
        "Group atomic lanes into 64-byte requests and issue each line's "
        "instruction groups together",
    )
    atomic_distinct_word_blocks = Param.Bool(
        False,
        "With atomic_lane_grouping: when no two active lanes of an atomic "
        "instruction share a word, make one request per 64-byte block "
        "(MI300X unit-stride case) instead of the per-quad grouping",
    )
    atomic_same_line_pipelining = Param.Bool(
        False,
        "With atomic_lane_grouping: issue an atomic instruction's requests "
        "while earlier atomic instructions to the same line are still in "
        "flight (never past a queued load or store). Needs the TCP's "
        "atomic_multi_inst",
    )
