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

#ifndef __MEM_RUBY_STRUCTURES_ALUFREELISTARRAY_HH__
#define __MEM_RUBY_STRUCTURES_ALUFREELISTARRAY_HH__

#include <deque>
#include <map>
#include <unordered_map>
#include <vector>

#include "base/intmath.hh"
#include "mem/ruby/common/TypeDefines.hh"
#include "mem/ruby/system/RubySystem.hh"
#include "sim/cur_tick.hh"

namespace gem5
{

namespace ruby
{

class ALUFreeListArray
{
  private:
    unsigned int numALUs;
    Tick accessLatency = 0;
    Tick clockPeriod = 0;

    class AccessRecord
    {
      public:
        AccessRecord(Addr line_addr, Tick start_tick, Tick end_tick) {
          this->lineAddr = line_addr;
          this->startTick = start_tick;
          this->endTick = end_tick;
        }

        Addr lineAddr;
        Tick startTick;
        Tick endTick;
    };

    // Queue of accesses from past accessLatency cycles
    int m_block_size_bits = 0;
    std::deque<AccessRecord> busyALUs;
    unsigned int occupiedALUs;

    // Service-queue model (queueAccess). Each of the numALUs ALUs keeps a
    // timeline: the end of its last booking (tail) and the idle gaps it left
    // before that (start -> end) that can still hold the shortest booking
    // (minOccupancy of a service time). An atomic runs on one ALU, so at
    // most numALUs run at once. A block serves one atomic at a time:
    // blockFree is when its last booked atomic ends.
    struct ALUTimeline
    {
        Tick tail = 0;
        std::map<Tick, Tick> gaps;
    };
    std::vector<ALUTimeline> alus;
    std::unordered_map<Addr, Tick> blockFree;
    double minOccupancy = 1.0;
  public:
    ALUFreeListArray(unsigned int num_ALUs, Tick access_latency);

    bool tryAccess(Addr addr);

    void reserve(Addr addr);

    // Service-queue model, used instead of tryAccess/reserve: an atomic on
    // bytes [start, end) never stalls. It starts once every block_bytes
    // block of the range has finished its earlier atomics and an ALU is
    // free for long enough, keeps its blocks busy for the same
    // (accessLatency - 1) cycles as reserve() and holds the ALU for
    // occupancy times that, and the function returns how long it waited
    // (0 if it starts at once).
    Tick queueAccess(Addr start, Addr end, Addr block_bytes,
                     double occupancy = 1.0);

    // Smallest occupancy queueAccess will be given (idle gaps shorter than
    // that booking are dropped).
    void
    setMinOccupancy(double occupancy)
    {
        assert(occupancy > 0.0 && occupancy <= 1.0);
        minOccupancy = occupancy;
    }

    Tick
    getLatency() const
    {
        assert(accessLatency > 0);
        return accessLatency;
    }

    void
    setClockPeriod(Tick _clockPeriod)
    {
        clockPeriod = _clockPeriod;
    }

    void
    setBlockSize(int block_size)
    {
        m_block_size_bits = floorLog2(block_size);
    }
};

} // namespace ruby
} // namespace gem5

#endif
