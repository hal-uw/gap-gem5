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
#include <cmath>
#include <iterator>

#include "base/intmath.hh"
#include "base/trace.hh"
#include "debug/AtomicALUQueue.hh"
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

Tick ALUFreeListArray::queueAccess(Addr start, Addr end, Addr block_bytes,
                                   double occupancy)
{
    if (accessLatency == 0)
        return 0;
    assert(start < end && block_bytes > 0);
    assert(start % block_bytes == 0 && end % block_bytes == 0);
    occupancy = std::clamp(occupancy, minOccupancy, 1.0);

    const Tick now = curTick();
    // The blocks are busy for service; the ALU for alu_service. Kept gaps
    // hold at least the shortest possible booking (keep).
    const Tick service = (accessLatency - 1) * clockPeriod;
    const Tick alu_service =
        std::max<Tick>(1, std::llround(occupancy * double(service)));
    const Tick keep =
        std::max<Tick>(1, std::llround(minOccupancy * double(service)));

    if (alus.size() != numALUs)
        alus.assign(numALUs, ALUTimeline());

    // Forget blocks that have been idle for a while.
    if (blockFree.size() > 4096) {
        for (auto it = blockFree.begin(); it != blockFree.end();)
            it = it->second <= now ? blockFree.erase(it) : std::next(it);
    }

    // The atomic's own blocks serve one atomic at a time, in arrival order.
    Tick ready = now;
    for (Addr b = start; b < end; b += block_bytes) {
        auto it = blockFree.find(b);
        if (it != blockFree.end())
            ready = std::max(ready, it->second);
    }

    // Earliest start at or after ready on any ALU: the first idle gap (in
    // start order, from the one holding ready) that still fits alu_service
    // from max(gap start, ready), or else the ALU's tail.
    Tick begin = MaxTick;
    unsigned best = 0;
    auto best_gap = alus[0].gaps.end();
    for (unsigned k = 0; k < numALUs; ++k) {
        auto &alu = alus[k];
        while (!alu.gaps.empty() && alu.gaps.begin()->second <= now)
            alu.gaps.erase(alu.gaps.begin());
        Tick p = std::max(ready, alu.tail);
        auto gap = alu.gaps.end();
        auto it = alu.gaps.upper_bound(ready);
        if (it != alu.gaps.begin())
            --it;                               // starts at or before ready
        for (; it != alu.gaps.end() && it->first < p; ++it) {
            const Tick s = std::max(it->first, ready);
            if (s + alu_service <= it->second) {
                p = s;
                gap = it;
                break;
            }
        }
        if (p < begin) {
            begin = p;
            best = k;
            best_gap = gap;
        }
    }

    // Book it on that ALU, keeping the idle parts that can still hold the
    // shortest booking.
    auto &alu = alus[best];
    const Tick alu_finish = begin + alu_service;
    if (best_gap == alu.gaps.end()) {
        assert(begin >= alu.tail);
        if (begin - alu.tail >= keep)
            alu.gaps.emplace(alu.tail, begin);
        alu.tail = alu_finish;
    } else {
        const Tick gap_start = best_gap->first, gap_end = best_gap->second;
        assert(gap_start <= begin && alu_finish <= gap_end);
        alu.gaps.erase(best_gap);
        if (begin - gap_start >= keep)
            alu.gaps.emplace(gap_start, begin);
        if (gap_end - alu_finish >= keep)
            alu.gaps.emplace(alu_finish, gap_end);
    }
    for (Addr b = start; b < end; b += block_bytes)
        blockFree[b] = begin + service;
    DPRINTF(AtomicALUQueue, "this %p block %#x..%#x wait %llu alu %d "
            "service %llu alu_service %llu\n", this, start, end, begin - now,
            best, service, alu_service);
    return begin - now;
}

} // namespace ruby
} // namespace gem5
