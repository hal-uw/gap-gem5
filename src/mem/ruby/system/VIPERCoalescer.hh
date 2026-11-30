/*
 * Copyright (c) 2013-2015 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef __MEM_RUBY_SYSTEM_VIPERCOALESCER_HH__
#define __MEM_RUBY_SYSTEM_VIPERCOALESCER_HH__

#include <array>
#include <iostream>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "mem/ruby/common/Address.hh"
#include "mem/ruby/common/Consumer.hh"
#include "mem/ruby/protocol/PrefetchBit.hh"
#include "mem/ruby/protocol/RubyAccessMode.hh"
#include "mem/ruby/protocol/RubyRequestType.hh"
#include "mem/ruby/system/GPUCoalescer.hh"
#include "mem/ruby/system/RubyPort.hh"

namespace gem5
{

struct VIPERCoalescerParams;

namespace ruby
{

class DataBlock;
class CacheMsg;
struct MachineID;
class CacheMemory;

class VIPERCoalescer : public GPUCoalescer
{
  public:
    typedef VIPERCoalescerParams Params;
    VIPERCoalescer(const Params &);
    ~VIPERCoalescer();
    void writeCompleteCallback(Addr address, uint64_t instSeqNum);
    void invTCPCallback(Addr address);
    void invTCCCallback(Addr address);
    RequestStatus makeRequest(PacketPtr pkt) override;
    void issueRequest(CoalescedRequest* crequest) override;

  private:
    // One wave64 instruction; nullopt marks an inactive lane. The caller
    // supplies naturally aligned, equal-width 4- or 8-byte accesses.
    using AtomicLaneAddresses = std::array<std::optional<Addr>, 64>;

    struct AtomicCoalescingGroup
    {
        Addr blockAddr;               // Aligned 64-byte block.
        unsigned originQuad;          // Unchanged when a lookup joins.
        std::vector<unsigned> lanes;  // One operation per lane.
    };

    struct AtomicCoalescingResult
    {
        unsigned numLookups = 0;
        std::vector<AtomicCoalescingGroup> groups;
    };

    // Group atomic lanes using quarter-interleaved quads and repeated-word
    // lookups. Join only the preceding request when the 64-byte block
    // matches, the originating quad differs, and no word overlaps.
    // Words in a lookup are ordered by address, copies by lane ID.
    // An instruction whose active lanes all use different words instead
    // gets one request per 64-byte block, in the order the quads first
    // reach each block (MI300X unit-stride case).
    static AtomicCoalescingResult groupAtomicLanes(
        const AtomicLaneAddresses &addresses);

    void coalescePackets(PerInstPackets &packets) override;
    void issueReadyRequests(Addr address) override;

    void invTCP();
    void invTCC(PacketPtr pkt);

    // make write-complete response packets from original write request packets
    void makeWriteCompletePkts(CoalescedRequest* crequest);

    const bool m_atomic_lane_grouping;
    const bool m_atomic_same_line_pipelining;
    // Store requests per store_request_bytes block (0: per line)
    const int m_store_request_bytes;
    // Split stores: write-through acks still expected per (instruction,
    // line); the line's write-complete packets go back on the last one.
    std::map<std::pair<uint64_t, Addr>, int> m_storeAcksPending;

    void coalesceStoreBlocks(PerInstPackets &packets);

    // current cache invalidation packet
    // nullptr if there is no active cache invalidation request
    PacketPtr m_cache_inv_pkt;

    // number of remaining cache lines to be invalidated in TCP
    int m_num_pending_invs;

    // outstanding L2 invalidate packets
    std::unordered_map<Addr, std::vector<PacketPtr>> m_pending_invl2s;

    // a map of instruction sequence number and corresponding pending
    // write-complete response packets. Each write-complete response
    // corresponds to a pending store request that is waiting for
    // writeCompleteCallback. We may have multiple pending store requests per
    // wavefront at a time. Each time writeCompleteCallback is called, an entry
    // with a corresponding seqNum is popped off from map and returned to
    // compute unit.
    std::unordered_map<uint64_t, std::vector<PacketPtr>> m_writeCompletePktMap;
};

} // namespace ruby
} // namespace gem5

#endif //__MEM_RUBY_SYSTEM_VIPERCOALESCER_HH__
