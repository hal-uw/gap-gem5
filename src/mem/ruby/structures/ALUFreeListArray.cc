/*
 * Copyright (c) 2023 The University of Wisconsin
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "mem/ruby/structures/ALUFreeListArray.hh"

#include <algorithm>
#include <iterator>

#include "base/intmath.hh"
#include "mem/ruby/system/RubySystem.hh"
#include "sim/cur_tick.hh"

namespace gem5
{

namespace ruby
{

/*
*
* Models num_ALUs pipelined atomic ALUs with a depth of access_latency ticks.
* Rather than reserving ALUs, this class assumes multiple requests can go
* through an ALU at the same time. As such, up to numALU new requests can
* go through at once, with the caveat that a line already being processed
* in an ALU can't start processing again until the previous request has exited
* the pipeline.
*
* ALUs aren't mapped directly to cache lines. Rather, ALUs are treated as
* a free list.
*
* Behavior:
*   Requests will go through unless one/both of the following are met:
*       - There have been more than [numALUs] requests in the current cycle
*       - The same line has been accessed in the past accessLatency ticks
*/

ALUFreeListArray::ALUFreeListArray(unsigned int num_ALUs, Tick access_latency)
{
    this->numALUs = num_ALUs;
    this->accessLatency = access_latency;

    occupiedALUs = 0;
}

bool ALUFreeListArray::tryAccess(Addr addr)
{
    if (accessLatency == 0)
        return true;

    uint32_t accesses_this_tick = 0;

    while (accesses_this_tick < numALUs) {
        if (busyALUs.size() > 0 &&
            busyALUs.back().endTick < curTick()) {
            busyALUs.pop_back();
            occupiedALUs--;
        } else {
            break;
        }
        accesses_this_tick++;
    }

    if (occupiedALUs >= numALUs) {
        return false;
    }

    for (AccessRecord& record: busyALUs) {
        if (record.lineAddr == makeLineAddress(addr, m_block_size_bits)) {
            return false;
        }
    }

    return true;
}

void ALUFreeListArray::reserve(Addr addr)
{
    if (accessLatency == 0)
        return;
    // Only called after tryAccess, so we know queue is up to date and that
    // the access is valid

    busyALUs.push_front(
            AccessRecord(makeLineAddress(addr, m_block_size_bits),
            curTick(), curTick() + ((accessLatency - 1) * clockPeriod)));

    occupiedALUs++;
}

Tick ALUFreeListArray::queueAccess(Addr start, Addr end, Addr block_bytes)
{
    if (accessLatency == 0)
        return 0;
    assert(start < end && block_bytes > 0);
    assert(start % block_bytes == 0 && end % block_bytes == 0);

    const Tick now = curTick();
    const Tick service = (accessLatency - 1) * clockPeriod;
    auto own = [&](Addr b) { return b >= start && b < end; };

    // Blocks whose last booked atomic has finished are idle: forget them.
    for (auto it = blockBusy.begin(); it != blockBusy.end();) {
        it = it->second.end <= now ? blockBusy.erase(it) : std::next(it);
    }

    // The atomic's own blocks serve one atomic at a time, in arrival order.
    Tick begin = now;
    for (Addr b = start; b < end; b += block_bytes) {
        auto it = blockBusy.find(b);
        if (it != blockBusy.end())
            begin = std::max(begin, it->second.end);
    }

    // At most numALUs blocks are served at once: while numALUs other blocks'
    // busy runs overlap [begin, begin + service), move begin to the earliest
    // end among them.
    while (true) {
        unsigned overlapping = 0;
        Tick earliest_end = MaxTick;
        for (const auto &[b, run] : blockBusy) {
            if (!own(b) && run.start < begin + service && run.end > begin) {
                ++overlapping;
                earliest_end = std::min(earliest_end, run.end);
            }
        }
        if (overlapping < numALUs)
            break;
        begin = earliest_end;
    }

    // Book the atomic: it extends each own block's busy run, or starts a new
    // run if the block would otherwise be idle before it.
    const Tick finish = begin + service;
    for (Addr b = start; b < end; b += block_bytes) {
        auto [it, inserted] = blockBusy.try_emplace(b, BusyRun{begin, finish});
        if (!inserted) {
            if (it->second.end < begin)
                it->second.start = begin;
            it->second.end = finish;
        }
    }
    return begin - now;
}

} // namespace ruby
} // namespace gem5
